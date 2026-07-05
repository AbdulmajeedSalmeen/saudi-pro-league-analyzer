import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from predict import (build_pipeline, simulate_season_multi, predict_match_proba,
                      build_feature_row)
from squad_analytics import (get_age_identity, get_squad_turnover, get_nationality_breakdown,
                              get_age_trend_series, get_all_teams_age_snapshot, AGE_TRAITS)

st.set_page_config(page_title="Saudi Pro League · Data Hub", page_icon="⚽", layout="wide")

DARK="#080B14"; CARD="#10162A"; LINE="#1C2440"
MUTED="#7C87A8"; WHITE="#EDEFF7"
GREEN="#1FCB82"; GOLD="#FFC83D"; RED="#FF5A5F"; BLUE="#7C6CF0"; PURPLE="#A66CFF"
SPECTRUM="linear-gradient(95deg,#1FCB82 0%,#FFC83D 30%,#FF8C42 55%,#FF5A5F 78%,#7C6CF0 100%)"

# ════════════════════════════════════════════════════
# i18n LAYER — team names + UI strings, English/Arabic
# ════════════════════════════════════════════════════
TEAM_AR = {
    "Abha": "أبها", "Al Ahli": "الأهلي", "Al Ettifaq": "الاتفاق", "Al Fateh": "الفتح",
    "Al Fayha": "الفيحاء", "Al Hazem": "الحزم", "Al Hilal": "الهلال", "Al Ittihad": "الاتحاد",
    "Al Khaleej": "الخليج", "Al Kholood": "الخلود", "Al Najmah": "النجمة", "Al Nassr": "النصر",
    "Al Okhdood": "الأخدود", "Al Qadsiah": "القادسية", "Al Raed": "الرائد", "Al Riyadh": "الرياض",
    "Al Shabab": "الشباب", "Al Taawoun": "التعاون", "Al Tai": "الطائي", "Al Wehda": "الوحدة",
    "Al-Ain": "العين", "Al-Ansar": "الأنصار", "Al-Baten": "الباطن", "Al-Faisaly": "الفيصلي",
    "Al-Nahda": "النهضة", "Al-Orobah": "العروبة", "Al-Shoalah": "الشعلة", "Aladalah": "العدالة",
    "Damac": "ضمك", "Hajer": "هجر", "Najran SC": "نجران", "Neom S.C.": "نيوم", "Ohod": "أحد",
}

COL_AR = {
    "season":"الموسم","gameweek":"الجولة","home_team":"المستضيف","away_team":"الضيف",
    "score":"النتيجة","city":"المدينة","venue":"الملعب","attendance":"الحضور",
    "total_goals":"الأهداف","Season":"الموسم","Champion":"البطل","Points":"النقاط",
    "Winning Margin (pts)":"فرق النقاط",
}

TRAITS = {
    "attack":        ("⚡","High-Octane Attack","One of the league's most potent attacking sides",
                            "هجوم صاروخي","واحد من أقوى الفرق هجومياً في الدوري"),
    "def_fortress":  ("🛡️","Defensive Fortress","Concedes far fewer goals than the league average",
                            "قلعة دفاعية","يستقبل أهدافاً أقل بكثير من متوسط الدوري"),
    "leaky":         ("🕳️","Leaky Defense","Concedes goals at an above-average rate",
                            "دفاع هش","يستقبل أهدافاً بمعدل أعلى من المتوسط"),
    "home_fortress": ("🏠","Home Fortress","Significantly stronger at home than on the road",
                            "قوة في الديار","أقوى بكثير على أرضه من خارجها"),
    "road_warrior":  ("🛣️","Road Warriors","Performs better away than at home — unusual for the SPL",
                            "محارب خارج الديار","يؤدي بشكل أفضل خارج أرضه — أمر غير معتاد في الدوري"),
    "punching":      ("🌱","Punching Above Their Weight","Outperforming what their squad value would suggest",
                            "يتفوق على إمكانياته","يقدم أداءً أفضل من قيمة تشكيلته"),
    "galacticos":    ("👑","Galácticos","One of the biggest spenders in the league",
                            "نجوم باهظة الثمن","واحد من أكثر الفرق إنفاقاً في الدوري"),
    "one_man":       ("🎯","One-Man Show","Heavily reliant on a single star striker",
                            "اعتماد على نجم واحد","يعتمد بشكل كبير على هداف واحد"),
    "balanced":      ("⚖️","Well-Balanced Side","No extreme strengths or weaknesses this season",
                            "فريق متوازن","لا توجد نقاط قوة أو ضعف متطرفة هذا الموسم"),
}

T = {
 "en": {
  "sidebar_league":"Saudi Pro League","sidebar_hub":"Data Hub","badge_ml":"ML","badge_seasons":"15 Seasons",
  "m_matches":"Total Matches","m_goals":"Total Goals","m_teams":"Teams Analysed","m_acc":"Model Accuracy",
  "m_acc_val":"50%  (+50% vs random)",
  "facts":"🏆 Most titles: {t1} (6)<br>⚡ Longest win streak: {t1} (24 games)<br>🔥 Record score: {t2} 5–5 {t3} (2021/22)",
  "star_gh":"⭐ Star on GitHub",
  "hero_eyebrow":"⚽ Roshn Saudi League · Live Data Hub","hero_title":"Saudi Pro League Analyzer",
  "hero_sub":"Machine learning · 15 seasons · 3,392 matches · real squad + AFC + player data · Predicted next champion: ",
  "tab1":"🔮 Match Predictor","tab2":"🥊 Beat the Model","tab3":"🏆 Next Season Forecast",
  "tab4":"⚔️ Head to Head","tab5":"👤 Team Profile","tab6":"📜 All-Time Records","tab7":"📈 Analytics","tab8":"🧬 Squad DNA",
  "pick_fixture":"Pick a fixture","home_team":"🏠 Home Team","away_team":"✈️ Away Team","vs":"VS",
  "predict_btn":"⚡ Predict Result","win":"Win","draw":"Draw",
  "team_dna":"Team DNA Comparison","team_comp":"Team Comparison",
  "pts_game":"Pts/Game","streak":"Streak","titles_lbl":"Titles","title_chance":"Title Chance",
  "quick_h2h":"Quick Head-to-Head","draws":"Draws","total":"Total",
  "gh_default":"see all the ML code behind this prediction",
  "btm_question":"Can you out-predict the Random Forest?",
  "btm_caption":"You'll see a real historical SPL fixture with the score hidden. Guess the result before the model reveals its own prediction — then we check who was actually right.",
  "you":"You","rounds_played":"rounds played","model":"Model",
  "gameweek":"Gameweek","score_hidden":"Score hidden — who do you think won?",
  "final_score":"Final Score","actual_result":"Actual Result","your_guess":"Your Guess",
  "model_predicted":"Model Predicted","confident":"confident",
  "beat_model_msg":"🎉 You beat the model on this one!","model_got_it":"🤖 The model got this one — better luck next round.",
  "both_correct":"🤝 You both called it correctly.","tough_one":"😅 Tough one — neither of you got it. Even the pros miss these.",
  "next_matchup":"▶ Next Matchup","reset_score":"🔄 Reset Score",
  "gh_btm":"see how the model makes these predictions",
  "most_likely_champ":"Most likely champion · ","avg_pts_word":" avg predicted points · ","win_prob_word":"% win probability",
  "based_on_30":"Based on 30 Monte Carlo simulations of a full 34-gameweek season",
  "predicted_table":"Predicted Final Table (avg of 30 simulations)",
  "legend_zones":"🥇 Champion &nbsp;|&nbsp; 🟢 Top 4 (AFC CL) &nbsp;|&nbsp; 🔵 Top 6 &nbsp;|&nbsp; 🔴 Relegation",
  "title_word":"title","points_pred":"Points Prediction","title_race_prob":"Title Race Probability",
  "live_walkthrough":"Live Simulation Walkthrough",
  "walkthrough_caption":"Run one full 34-gameweek simulation and watch the title race develop gameweek by gameweek.",
  "run_sim_btn":"▶ Run Single Simulation","simulating":"Simulating 34 gameweeks…",
  "sim_champ_msg":"🏆 Simulated champion: **{team}** with **{pts} points**",
  "gh_sim":"see the Monte Carlo simulation code",
  "all_time_h2h":"All-Time Head to Head","team_a":"Team A","team_b":"Team B",
  "no_h2h":"No historical matches found between these teams.","goals":"Goals","matches":"Matches",
  "win_share":"Win share","goals_per_season":"Goals per season",
  "next_meeting":"Next Meeting Prediction","match_history":"Match History",
  "gh_h2h":"explore the full dataset and scraping code",
  "select_team":"Select Team","team_dna_card":"Team DNA",
  "wins":"Wins","losses":"Losses","goals_fa":"Goals F/A",
  "best_streak":"Best streak","win_rate":"Win rate","next_title_chance":"Next title chance",
  "pts_per_season":"— Points per Season","biggest_wins":"Biggest Wins","worst_defeats":"Worst Defeats",
  "gh_profile":"explore how we built the team form model",
  "all_time_records":"All-Time Records & Milestones","title_winners":"🏆 Title Winners",
  "win_streaks":"⚡ Longest Win Streaks","consec_wins":"consecutive wins",
  "most_goals_alltime":"🎯 Most Goals All-Time","goals_word":"goals",
  "highest_scoring":"🔥 Highest-Scoring Matches","season_champs":"📅 Season-by-Season Champions",
  "peak_attendance":"🏟️ Peak Attendance","gh_records":"all 15 seasons of data — scraped and cleaned",
  "season_drilldown":"Season Drill-Down","season_word":"Season","champion_word":"Champion",
  "avg_goals":"Avg Goals","home_win_pct":"Home Win%",
  "gh_analytics":"explore all 15 seasons of data on GitHub",
  "gh_box_title":"⭐ Like what you see? Check out the full project",
  "gh_box_sub":"All the ML code, data scraping, and analysis behind this app — open source on GitHub",
  "gh_view_btn":"View on GitHub →",
 },
 "ar": {
  "sidebar_league":"الدوري السعودي للمحترفين","sidebar_hub":"مركز البيانات","badge_ml":"تعلم آلي","badge_seasons":"15 موسماً",
  "m_matches":"إجمالي المباريات","m_goals":"إجمالي الأهداف","m_teams":"الفرق المحلَّلة","m_acc":"دقة النموذج",
  "m_acc_val":"50٪ (+50% عن العشوائي)",
  "facts":"🏆 أكثر الألقاب: {t1} (6)<br>⚡ أطول سلسلة انتصارات: {t1} (24 مباراة)<br>🔥 أعلى نتيجة: {t2} 5–5 {t3} (2021/22)",
  "star_gh":"⭐ تابعنا على GitHub",
  "hero_eyebrow":"⚽ دوري روشن السعودي · مركز بيانات مباشر","hero_title":"محلل الدوري السعودي للمحترفين",
  "hero_sub":"تعلم آلي · 15 موسماً · 3,392 مباراة · بيانات حقيقية للفرق والدوري الآسيوي واللاعبين · البطل المتوقع للموسم القادم: ",
  "tab1":"🔮 توقع المباريات","tab2":"🥊 تحدى النموذج","tab3":"🏆 توقعات الموسم القادم",
  "tab4":"⚔️ المواجهات المباشرة","tab5":"👤 ملف الفريق","tab6":"📜 الأرقام القياسية","tab7":"📈 التحليلات","tab8":"🧬 الحمض النووي للتشكيلة",
  "pick_fixture":"اختر المباراة","home_team":"🏠 الفريق المستضيف","away_team":"✈️ الفريق الضيف","vs":"ضد",
  "predict_btn":"⚡ توقع النتيجة","win":"فوز","draw":"تعادل",
  "team_dna":"مقارنة الأداء بين الفريقين","team_comp":"مقارنة الفريقين",
  "pts_game":"نقاط/مباراة","streak":"السلسلة","titles_lbl":"الألقاب","title_chance":"فرصة اللقب",
  "quick_h2h":"مواجهات مباشرة سريعة","draws":"تعادل","total":"الإجمالي",
  "gh_default":"شاهد كل كود تعلم الآلة المستخدم في هذا التوقع",
  "btm_question":"هل تستطيع التفوق على نموذج Random Forest؟",
  "btm_caption":"ستشاهد مباراة حقيقية من تاريخ الدوري مع إخفاء النتيجة. خمّن النتيجة قبل أن يكشف النموذج عن توقعه — ثم نتحقق من كان الأقرب للصواب.",
  "you":"أنت","rounds_played":"جولة لُعبت","model":"النموذج",
  "gameweek":"الجولة","score_hidden":"النتيجة مخفية — من تتوقع أن يفوز؟",
  "final_score":"النتيجة النهائية","actual_result":"النتيجة الفعلية","your_guess":"تخمينك",
  "model_predicted":"توقع النموذج","confident":"ثقة",
  "beat_model_msg":"🎉 تفوقت على النموذج في هذه الجولة!","model_got_it":"🤖 النموذج توقعها بشكل صحيح — حظ أفضل في الجولة القادمة.",
  "both_correct":"🤝 كلاكما توقع النتيجة بشكل صحيح.","tough_one":"😅 مباراة صعبة — لم يتوقعها أي منكما. حتى المحترفون يخطئون في مثل هذه.",
  "next_matchup":"▶ المباراة التالية","reset_score":"🔄 إعادة تصفير النقاط",
  "gh_btm":"شاهد كيف يقوم النموذج بهذه التوقعات",
  "most_likely_champ":"البطل الأكثر ترجيحاً · ","avg_pts_word":" نقطة متوقعة بالمعدل · ","win_prob_word":"٪ فرصة الفوز باللقب",
  "based_on_30":"بناءً على 30 محاكاة مونتي كارلو لموسم كامل من 34 جولة",
  "predicted_table":"الجدول النهائي المتوقع (بمعدل 30 محاكاة)",
  "legend_zones":"🥇 البطل &nbsp;|&nbsp; 🟢 المراكز الأربعة الأولى (دوري آسيا) &nbsp;|&nbsp; 🔵 المراكز الستة الأولى &nbsp;|&nbsp; 🔴 الهبوط",
  "title_word":"لقب","points_pred":"توقع النقاط","title_race_prob":"احتمالية حسم اللقب",
  "live_walkthrough":"محاكاة مباشرة خطوة بخطوة",
  "walkthrough_caption":"شغّل محاكاة كاملة لموسم من 34 جولة وشاهد سباق اللقب يتطور أسبوعاً بعد أسبوع.",
  "run_sim_btn":"▶ تشغيل محاكاة واحدة","simulating":"جارٍ محاكاة 34 جولة…",
  "sim_champ_msg":"🏆 البطل في المحاكاة: **{team}** بـ **{pts} نقطة**",
  "gh_sim":"شاهد كود محاكاة مونتي كارلو",
  "all_time_h2h":"المواجهات التاريخية","team_a":"الفريق أ","team_b":"الفريق ب",
  "no_h2h":"لا توجد مباريات سابقة بين هذين الفريقين.","goals":"الأهداف","matches":"المباريات",
  "win_share":"نسبة الفوز","goals_per_season":"الأهداف في كل موسم",
  "next_meeting":"توقع المواجهة القادمة","match_history":"سجل المواجهات",
  "gh_h2h":"استكشف البيانات الكاملة وكود الجمع",
  "select_team":"اختر الفريق","team_dna_card":"هوية الفريق",
  "wins":"الفوز","losses":"الخسارة","goals_fa":"له / عليه",
  "best_streak":"أفضل سلسلة","win_rate":"نسبة الفوز","next_title_chance":"فرصة اللقب القادم",
  "pts_per_season":"— النقاط في كل موسم","biggest_wins":"أكبر الانتصارات","worst_defeats":"أثقل الهزائم",
  "gh_profile":"استكشف كيف بنينا نموذج أداء الفريق",
  "all_time_records":"الأرقام القياسية والإنجازات","title_winners":"🏆 حاملو اللقب",
  "win_streaks":"⚡ أطول سلاسل الانتصارات","consec_wins":"انتصارات متتالية",
  "most_goals_alltime":"🎯 الأكثر تسجيلاً على الإطلاق","goals_word":"هدف",
  "highest_scoring":"🔥 المباريات الأكثر أهدافاً","season_champs":"📅 أبطال كل موسم",
  "peak_attendance":"🏟️ أعلى حضور جماهيري","gh_records":"كل بيانات 15 موسماً — مجمّعة ومنظّفة",
  "season_drilldown":"تفاصيل الموسم","season_word":"الموسم","champion_word":"البطل",
  "avg_goals":"متوسط الأهداف","home_win_pct":"نسبة الفوز بالديار",
  "gh_analytics":"استكشف بيانات 15 موسماً على GitHub",
  "gh_box_title":"⭐ أعجبك ما رأيت؟ تفقد المشروع كامل",
  "gh_box_sub":"كل كود تعلم الآلة وجمع البيانات والتحليل خلف هذا التطبيق — مفتوح المصدر على GitHub",
  "gh_view_btn":"عرض على GitHub ←",
 },
}

GITHUB_URL = "https://github.com/AbdulmajeedSalmeen/saudi-pro-league-analyzer"

# ── Base styling (language-independent) ──────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Cairo:wght@500;700;900&display=swap');
html,body,[class*="css"]{{font-family:'IBM Plex Sans',sans-serif;background:{DARK};color:{WHITE};}}
.block-container{{padding:1.2rem 2rem 3rem;}}
[data-testid="stSidebar"]{{background:#060812;border-right:1px solid {LINE};}}
[data-testid="stSidebar"] *{{color:{WHITE}!important;}}
[data-testid="metric-container"]{{background:{CARD};border:1px solid {LINE};border-radius:8px;padding:12px 16px;}}
[data-testid="stMetricLabel"]{{color:{MUTED}!important;font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;}}
[data-testid="stMetricValue"]{{color:{WHITE}!important;font-family:'IBM Plex Mono',monospace;font-size:1.5rem;font-weight:700;}}
[data-testid="stTabs"] [role="tab"]{{position:relative;color:{MUTED};font-weight:600;font-size:.78rem;letter-spacing:.05em;text-transform:uppercase;padding:.5rem .9rem;}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{{color:{WHITE};}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]::after{{content:"";position:absolute;left:6px;right:6px;bottom:-2px;height:3px;background:{SPECTRUM};}}
.stButton>button{{background:{GREEN};color:#04140C;font-weight:700;border:none;border-radius:5px;padding:.55rem 1.3rem;font-size:.82rem;letter-spacing:.04em;text-transform:uppercase;}}
.stButton>button:hover{{background:#28e093;}}
.card{{background:{CARD};border:1px solid {LINE};border-radius:8px;padding:1.2rem 1.5rem;}}
.section-label{{font-size:.68rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:{MUTED};margin-bottom:.6rem;border-inline-start:3px solid {GREEN};padding-inline-start:8px;}}
.cut-corner{{position:relative;clip-path:polygon(0 0,calc(100% - 22px) 0,100% 22px,100% 100%,0 100%);overflow:hidden;}}
.cut-corner::before{{content:"";position:absolute;top:0;left:0;right:0;height:4px;background:{SPECTRUM};}}
.hero{{background:repeating-linear-gradient(115deg,#0A0F1E 0px,#0A0F1E 2px,{DARK} 2px,{DARK} 4px);border:1px solid {LINE};padding:2.2rem 2.6rem;margin-bottom:1.5rem;}}
.hero h1{{font-family:'Anton',sans-serif;text-transform:uppercase;letter-spacing:.01em;font-size:2.5rem;font-weight:400;color:{WHITE};margin:.4rem 0 .4rem;}}
.hero h1.ar-font{{font-family:'Cairo',sans-serif;text-transform:none;font-weight:900;}}
.hero .sub{{color:{MUTED};font-size:.88rem;}}
.hero .eyebrow{{font-size:.68rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:{GOLD};}}
.badge{{display:inline-block;background:{GREEN};color:#04140C;font-size:.65rem;font-weight:800;padding:2px 9px;border-radius:3px;text-transform:uppercase;letter-spacing:.08em;margin-right:5px;}}
.badge-gold{{background:{GOLD}!important;}}
.srow{{display:flex;align-items:center;padding:9px 14px;border-radius:6px;margin-bottom:3px;border:1px solid {LINE};}}
.srow:hover{{background:#161d35;}}
.spos{{width:26px;font-family:'IBM Plex Mono',monospace;font-weight:700;color:{MUTED};font-size:.82rem;}}
.spos.g{{color:{GOLD};}}
.sname{{flex:1;font-weight:600;font-size:.88rem;}}
.spts{{font-family:'IBM Plex Mono',monospace;font-weight:700;font-size:.78rem;padding:2px 10px;border-radius:4px;}}
.champ{{background:{CARD};border:1px solid {LINE};padding:1.8rem 2rem;text-align:center;margin-bottom:1rem;}}
.champ .cname{{font-family:'Anton',sans-serif;text-transform:uppercase;font-size:2.1rem;font-weight:400;color:{GOLD};margin:.4rem 0;}}
.champ .cname.ar-font{{font-family:'Cairo',sans-serif;text-transform:none;font-weight:900;}}
.champ .csub{{color:{MUTED};font-size:.85rem;}}
.h2hbox{{background:{CARD};border:1px solid {LINE};border-radius:6px;padding:1rem;text-align:center;}}
.h2hnum{{font-family:'IBM Plex Mono',monospace;font-size:2.1rem;font-weight:700;}}
.h2hlbl{{font-size:.68rem;color:{MUTED};text-transform:uppercase;letter-spacing:.07em;}}
.predbox{{background:{CARD};border:1px solid {LINE};border-radius:6px;padding:1.5rem;text-align:center;}}
.predpct{{font-family:'IBM Plex Mono',monospace;font-size:2.6rem;font-weight:700;}}
.predlbl{{font-size:.78rem;color:{MUTED};margin-top:.3rem;}}
.reccard{{background:{CARD};border:1px solid {LINE};border-radius:6px;padding:1rem 1.2rem;margin-bottom:.5rem;}}
.reccard .rtitle{{font-size:.7rem;color:{MUTED};text-transform:uppercase;letter-spacing:.08em;margin-bottom:.3rem;}}
.reccard .rval{{font-family:'IBM Plex Mono',monospace;font-size:1.05rem;font-weight:700;}}
.ghbox{{background:#0a0e1c;border:1px solid {LINE};border-inline-start:3px solid {GREEN};border-radius:6px;padding:1.5rem 2rem;margin:1rem 0;}}
.ghbox h3{{color:{WHITE};font-size:1rem;margin:0 0 .5rem;}}
.ghbox .ghsub{{color:{MUTED};font-size:.82rem;margin-bottom:.8rem;}}
.ghbtn{{display:inline-block;background:{GREEN};color:#04140C;font-weight:700;font-size:.82rem;padding:7px 18px;border-radius:5px;text-decoration:none;letter-spacing:.03em;}}
.ghbtn:hover{{background:#28e093;}}
.identity-card{{background:{CARD};border:1px solid {LINE};border-radius:8px;padding:1.5rem 1.8rem;margin-bottom:1rem;}}
.identity-headline{{font-family:'Anton',sans-serif;text-transform:uppercase;font-size:1.3rem;font-weight:400;margin:.3rem 0;}}
.identity-headline.ar-font{{font-family:'Cairo',sans-serif;text-transform:none;font-weight:900;}}
.identity-sub{{color:{MUTED};font-size:.85rem;margin-bottom:.8rem;}}
.trait-chip{{display:inline-block;background:#161d35;border:1px solid {LINE};border-radius:4px;padding:5px 14px;margin:3px 4px 3px 0;font-size:.78rem;}}
.score-pill{{display:inline-block;font-family:'IBM Plex Mono',monospace;padding:8px 20px;border-radius:5px;font-weight:700;font-size:1.1rem;margin:0 6px;}}
.vs-card{{background:{CARD};border:1px solid {LINE};padding:1.8rem;text-align:center;}}
.vs-card .matchup.ar-font{{font-family:'Cairo',sans-serif;text-transform:none;font-weight:700;}}
::-webkit-scrollbar{{width:3px;}}::-webkit-scrollbar-thumb{{background:{LINE};border-radius:4px;}}
</style>
""", unsafe_allow_html=True)

# Charts always render in English/Latin script — matplotlib's default fonts
# don't support Arabic shaping reliably across platforms (especially once
# deployed to Streamlit Cloud's Linux servers), so chart titles/axis labels
# stay English in both modes to guarantee they always render correctly.


# ── Load pipeline ────────────────────────────────────────
@st.cache_resource(show_spinner="Loading data and training model… / جارٍ تحميل البيانات وتدريب النموذج…")
def get_pipeline():
    return build_pipeline("data/spl_matches.csv", "data/team_features.csv",
                          "data/squad_features_by_season.csv")

pipeline      = get_pipeline()
model         = pipeline["model"]
le_home       = pipeline["le_home"]
le_away       = pipeline["le_away"]
latest_form   = pipeline["latest_form"]
teams         = pipeline["current_teams"]
latest_season = pipeline["latest_season"]
results       = pipeline["results"]
team_features = pipeline["team_features"]
feature_cols  = pipeline["feature_cols"]
features_df   = pipeline["features_df"]
squad_latest  = pipeline.get("squad_latest")

@st.cache_data
def get_multi_sim():
    return simulate_season_multi(model, le_home, le_away, latest_form, teams,
                                  feature_cols, team_features=team_features,
                                  squad_latest=squad_latest, n=30)

avg_pts, title_pct = get_multi_sim()
champion = avg_pts.index[0]

# ── Precompute records ────────────────────────────────────
@st.cache_data
def compute_records(_results):
    from collections import Counter
    title_map = {}
    for season in sorted(_results["season"].unique()):
        s = _results[_results["season"]==season]
        pts={}
        for _,r in s.iterrows():
            h,a=r["home_team"],r["away_team"]
            pts.setdefault(h,0);pts.setdefault(a,0)
            if r["result"]=="H":pts[h]+=3
            elif r["result"]=="A":pts[a]+=3
            else:pts[h]+=1;pts[a]+=1
        title_map[season]=max(pts,key=pts.get)
    titles=Counter(title_map.values())
    def streak(team):
        tm=_results[(_results["home_team"]==team)|(_results["away_team"]==team)].sort_values(["season","gameweek"])
        best=cur=0
        for _,r in tm.iterrows():
            ih=r["home_team"]==team
            win=(ih and r["result"]=="H") or (not ih and r["result"]=="A")
            if win:cur+=1;best=max(best,cur)
            else:cur=0
        return best
    all_t=pd.concat([_results["home_team"],_results["away_team"]]).unique()
    win_streaks={t:streak(t) for t in all_t}
    home_g=_results.groupby("home_team")["home_goals"].sum()
    away_g=_results.groupby("away_team")["away_goals"].sum()
    total_g=(home_g.add(away_g,fill_value=0)).sort_values(ascending=False)
    return title_map, titles, win_streaks, total_g

title_map, titles, win_streaks, total_goals_all = compute_records(results)

# ── Helpers ───────────────────────────────────────────────
_PLOTLY_BASE = dict(
    paper_bgcolor=CARD, plot_bgcolor=CARD,
    font=dict(color=WHITE, family="IBM Plex Sans, Cairo, sans-serif", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED)),
    legend=dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=WHITE)),
    hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font_color=WHITE),
)

def dark_fig(title="", height=350, **kwargs):
    layout = dict(**_PLOTLY_BASE, title=dict(text=title, font=dict(color=WHITE, size=13)), height=height)
    layout.update(kwargs)
    return go.Figure(layout=go.Layout(**layout))

def predict_match(home, away):
    return predict_match_proba(model, home, away, latest_form, le_home, le_away,
                                team_features, feature_cols, squad_latest=squad_latest)

def form_dots(team, n=5):
    s=results[results["season"]==latest_season]
    tm=s[(s["home_team"]==team)|(s["away_team"]==team)].sort_values("gameweek").tail(n)
    dots=""
    for _,r in tm.iterrows():
        ih=r["home_team"]==team
        win=(ih and r["result"]=="H") or (not ih and r["result"]=="A")
        draw=r["result"]=="D"
        color=GREEN if win else (GOLD if draw else RED)
        dots+=f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{color};margin:0 2px"></span>'
    return dots

def team_pts_in_season(team, season):
    s=results[results["season"]==season]
    pts=0
    for _,r in s.iterrows():
        if r["home_team"]==team:
            if r["result"]=="H":pts+=3
            elif r["result"]=="D":pts+=1
        elif r["away_team"]==team:
            if r["result"]=="A":pts+=3
            elif r["result"]=="D":pts+=1
    return pts

def get_team_identity(team):
    """Returns (headline_id, [trait_ids]) — language-neutral IDs, resolved via TRAITS."""
    trait_ids = []
    season_df = results[results["season"] == latest_season]
    matches = season_df[(season_df["home_team"]==team) | (season_df["away_team"]==team)]
    if matches.empty:
        matches = results[(results["home_team"]==team) | (results["away_team"]==team)].tail(20)
    if matches.empty:
        return "balanced", []

    gf = matches.apply(lambda r: r["home_goals"] if r["home_team"]==team else r["away_goals"], axis=1)
    ga = matches.apply(lambda r: r["away_goals"] if r["home_team"]==team else r["home_goals"], axis=1)
    gf_pg = gf.mean() if len(gf) else 0
    ga_pg = ga.mean() if len(ga) else 0
    league_gf_pg = season_df["total_goals"].mean() / 2 if len(season_df) else 1.2

    home_m = matches[matches["home_team"]==team]
    away_m = matches[matches["away_team"]==team]
    home_win_rate = (home_m["result"]=="H").mean() if len(home_m) else 0
    away_win_rate = (away_m["result"]=="A").mean() if len(away_m) else 0

    if gf_pg >= league_gf_pg * 1.25: trait_ids.append("attack")
    if ga_pg <= league_gf_pg * 0.65: trait_ids.append("def_fortress")
    if ga_pg >= league_gf_pg * 1.4: trait_ids.append("leaky")
    if home_win_rate - away_win_rate >= 0.25: trait_ids.append("home_fortress")
    if away_win_rate - home_win_rate >= 0.15: trait_ids.append("road_warrior")

    if team_features is not None and team in team_features.index:
        sv_rank = team_features["squad_value_eur"].rank(ascending=False)[team]
        n_teams = len(team_features)
        if sv_rank >= n_teams * 0.6 and gf_pg >= league_gf_pg: trait_ids.append("punching")
        if sv_rank <= n_teams * 0.25: trait_ids.append("galacticos")
        ts = team_features.loc[team,"top_scorer_goals"]; tgs = team_features.loc[team,"total_goals_season"]
        if tgs and tgs > 0 and ts/tgs >= 0.35: trait_ids.append("one_man")

    if not trait_ids: trait_ids.append("balanced")
    return trait_ids[0], trait_ids[1:4]

def trait_text(tid, lang):
    emoji, en_t, en_d, ar_t, ar_d = TRAITS[tid]
    return (emoji, ar_t, ar_d) if lang == "ar" else (emoji, en_t, en_d)


# ── Sidebar (language toggle lives here, defines `lang`/`t` for the rest) ─
with st.sidebar:
    lang_choice = st.radio("🌐 Language / اللغة", ["English", "العربية"],
                            horizontal=True, label_visibility="collapsed")
    lang = "ar" if lang_choice == "العربية" else "en"
    t = T[lang]
    ar_cls = " ar-font" if lang == "ar" else ""

    def tn(team):
        return TEAM_AR.get(team, team) if lang == "ar" else team

    def localize_df(df):
        if lang != "ar": return df
        d = df.copy()
        for col in ["home_team", "away_team", "Champion"]:
            if col in d.columns:
                d[col] = d[col].map(tn)
        return d.rename(columns=COL_AR)

    st.markdown(f'<div class="section-label">{t["sidebar_league"]}</div>', unsafe_allow_html=True)
    st.markdown(f"## {t['sidebar_hub']}")
    st.markdown(f'<span class="badge">{t["badge_ml"]}</span> <span class="badge badge-gold">{t["badge_seasons"]}</span><br><br>', unsafe_allow_html=True)
    st.metric(t["m_matches"], f"{len(results):,}")
    st.metric(t["m_goals"], f"{int(results['total_goals'].sum()):,}")
    st.metric(t["m_teams"], int(pd.concat([results['home_team'],results['away_team']]).nunique()))
    st.metric(t["m_acc"], t["m_acc_val"])
    st.divider()
    facts_html = t["facts"].format(t1=tn("Al Hilal"), t2=tn("Al Fateh"), t3=tn("Damac"))
    st.markdown(f'<div style="color:{MUTED};font-size:.73rem">{facts_html}</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown(f'<a style="color:{GREEN};font-size:.78rem;text-decoration:none;font-weight:700" href="{GITHUB_URL}" target="_blank">{t["star_gh"]}</a>', unsafe_allow_html=True)

# ── RTL page flip ──────────────────────────────────────────
# Applied AFTER the sidebar so `lang` is known. We deliberately avoid setting
# direction on Streamlit's outer structural containers (.stApp,
# stAppViewContainer, stHeader, stSidebar) because those control the
# sidebar-collapse flex layout and the hamburger button position — RTL on
# them causes the sidebar to glitch/snap to the wrong side when toggled.
# We only target the CONTENT areas: the inner text, markdown, metrics, and
# the sidebar content div (not the sidebar shell itself).
ALIGN = "right" if lang == "ar" else "left"
_rtl_rules = """
    direction: rtl;
    text-align: right;
""" if lang == "ar" else ""
st.markdown(f"""
<style>
/* ── Content areas: text direction ───────────────────────── */
.block-container,
[data-testid="stSidebarContent"],
[data-testid="stMarkdownContainer"],
[data-testid="stMetric"],
[data-testid="metric-container"] {{
    {_rtl_rules}
}}

/* ── Hard-protect Streamlit's structural chrome from RTL ── */
/* These control sidebar width, hamburger position, and     */
/* collapse animation — must stay LTR regardless of lang.  */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[class*="sidebar-toggle"],
[class*="hamburger"] {{
    direction: ltr !important;
}}
</style>
""", unsafe_allow_html=True)

def github_box(key="gh_default"):
    st.markdown(f"""
    <div class="ghbox">
      <h3>{t['gh_box_title']}</h3>
      <div class="ghsub">{t['gh_box_sub']} · {t[key]}</div>
      <a class="ghbtn" href="{GITHUB_URL}" target="_blank">{t['gh_view_btn']}</a>
    </div>
    """, unsafe_allow_html=True)

# ── Radar chart helper ─────────────────────────────────────────────────
def get_radar_values(team):
    f = latest_form[latest_form["team"] == team]
    form_points = float(f.iloc[0]["form_points"]) if not f.empty else 1.0
    form_scored = float(f.iloc[0]["form_scored"]) if not f.empty else 1.2
    form_conceded = float(f.iloc[0]["form_conceded"]) if not f.empty else 1.2
    if team_features is not None and team in team_features.index:
        tf = team_features.loc[team]
        squad_val = float(tf["squad_value_eur_norm"]); afc = float(tf["afc_coeff_norm"]); coach = float(tf["coach_winrate"])
    else:
        squad_val, afc, coach = 0.5, 0.5, 0.5
    attack = min(form_scored / 3.0, 1.0)
    defense = max(0.0, 1.0 - min(form_conceded / 3.0, 1.0))
    form_norm = min(form_points / 3.0, 1.0)
    return {"Attack":attack,"Defense":defense,"Squad Value":squad_val,"Coach":coach,"Form":form_norm,"AFC Pedigree":afc}

def radar_chart(home, away):
    home_d = get_radar_values(home); away_d = get_radar_values(away)
    cats = list(home_d.keys()); cats_closed = cats + [cats[0]]
    hv = list(home_d.values()); hv_c = hv + [hv[0]]
    av = list(away_d.values()); av_c = av + [av[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=hv_c, theta=cats_closed, name=tn(home),
        fill="toself", fillcolor=f"rgba(31,203,130,0.18)",
        line=dict(color=GREEN, width=2.5),
        hovertemplate="%{theta}: %{r:.2f}<extra>" + tn(home) + "</extra>",
    ))
    fig.add_trace(go.Scatterpolar(
        r=av_c, theta=cats_closed, name=tn(away),
        fill="toself", fillcolor=f"rgba(124,108,240,0.15)",
        line=dict(color=BLUE, width=2.5),
        hovertemplate="%{theta}: %{r:.2f}<extra>" + tn(away) + "</extra>",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=CARD,
            radialaxis=dict(visible=True, range=[0,1], tickfont=dict(color=MUTED, size=9),
                            gridcolor=LINE, linecolor=LINE),
            angularaxis=dict(tickfont=dict(color=WHITE, size=11), gridcolor=LINE, linecolor=LINE),
        ),
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        legend=dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=WHITE)),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font_color=WHITE),
        margin=dict(l=30, r=30, t=30, b=30),
        height=380,
    )
    return fig

# ── Hero ──────────────────────────────────────────────────
st.markdown(f"""
<div class="hero cut-corner">
  <div class="eyebrow">{t['hero_eyebrow']}</div>
  <h1 class="{ar_cls.strip()}">{t['hero_title']}</h1>
  <div class="sub">{t['hero_sub']}<strong style="color:{GOLD}">{tn(champion)}</strong></div>
</div>
""", unsafe_allow_html=True)

tab1,tab2,tab3,tab4,tab5,tab6,tab7,tab8 = st.tabs([t["tab1"],t["tab2"],t["tab3"],t["tab4"],t["tab5"],t["tab6"],t["tab7"],t["tab8"]])


# ════════════════════════════════════════════════════
# TAB 1 — MATCH PREDICTOR (+ Radar Chart)
# ════════════════════════════════════════════════════
with tab1:
    st.markdown(f'<div class="section-label">{t["pick_fixture"]}</div>', unsafe_allow_html=True)
    c1,cvs,c2=st.columns([5,1,5])
    with c1: home=st.selectbox(t["home_team"],teams,key="ph",format_func=tn)
    with cvs: st.markdown(f"<div style='text-align:center;font-size:1.4rem;font-weight:900;color:#333;padding-top:1.7rem'>{t['vs']}</div>",unsafe_allow_html=True)
    with c2: away=st.selectbox(t["away_team"],[x for x in teams if x!=home],key="pa",format_func=tn)

    if st.button(t["predict_btn"], use_container_width=True):
        proba=predict_match(home,away)
        if proba is not None:
            hw,dr,aw=proba; best=max(hw,dr,aw)
            p1,p2,p3=st.columns(3)
            for col,pct,label,color in [
                (p1,hw,f"🏠 {tn(home)} {t['win']}",GREEN if hw==best else WHITE),
                (p2,dr,f"🤝 {t['draw']}",GOLD if dr==best else WHITE),
                (p3,aw,f"✈️ {tn(away)} {t['win']}",BLUE if aw==best else WHITE)]:
                with col: st.markdown(f'<div class="predbox"><div class="predpct" style="color:{color}">{pct*100:.0f}%</div><div class="predlbl">{label}</div></div>',unsafe_allow_html=True)

            st.markdown("<br>",unsafe_allow_html=True)
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Bar(x=[hw], y=[""], orientation="h", name=f"{tn(home)} Win",
                marker_color=GREEN, hovertemplate=f"{tn(home)} Win: {hw*100:.0f}%<extra></extra>"))
            fig_prob.add_trace(go.Bar(x=[dr], y=[""], orientation="h", name=t["draw"],
                marker_color=GOLD, hovertemplate=f"{t['draw']}: {dr*100:.0f}%<extra></extra>"))
            fig_prob.add_trace(go.Bar(x=[aw], y=[""], orientation="h", name=f"{tn(away)} Win",
                marker_color=BLUE, hovertemplate=f"{tn(away)} Win: {aw*100:.0f}%<extra></extra>"))
            fig_prob.update_layout(barmode="stack", paper_bgcolor=DARK, plot_bgcolor=DARK,
                showlegend=True, legend=dict(orientation="h", bgcolor=DARK, font=dict(color=WHITE)),
                xaxis=dict(visible=False, range=[0,1]), yaxis=dict(visible=False),
                margin=dict(l=0,r=0,t=0,b=0), height=60,
                hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font_color=WHITE))
            st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})

            st.markdown("<br>",unsafe_allow_html=True)
            rc1, rc2 = st.columns([1, 1])
            with rc1:
                st.markdown(f'<div class="section-label">{t["team_dna"]}</div>',unsafe_allow_html=True)
                fig_radar = radar_chart(home, away)
                st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})
            with rc2:
                st.markdown(f'<div class="section-label">{t["team_comp"]}</div>',unsafe_allow_html=True)
                for team in [home, away]:
                    dots=form_dots(team)
                    f=latest_form[latest_form["team"]==team]
                    ppg=f"{f.iloc[0]['form_points']:.2f}" if not f.empty else "—"
                    t_titles=titles.get(team,0); t_streak=win_streaks.get(team,0)
                    champ_prob=title_pct.get(team,0)
                    st.markdown(f"""<div class="card" style="margin-bottom:.6rem">
                      <div style="font-weight:800;font-size:.95rem;margin-bottom:.5rem">{tn(team)}</div>
                      <div style="margin-bottom:.4rem">{dots}</div>
                      <div style="display:flex;gap:1rem;flex-wrap:wrap;font-size:.78rem">
                        <div><span style="color:{MUTED}">{t["pts_game"]}</span> <strong>{ppg}</strong></div>
                        <div><span style="color:{MUTED}">{t["streak"]}</span> <strong>{t_streak}</strong></div>
                        <div><span style="color:{MUTED}">{t["titles_lbl"]}</span> <strong style="color:{GOLD}">{t_titles}</strong></div>
                        <div><span style="color:{MUTED}">{t["title_chance"]}</span> <strong style="color:{GREEN}">{champ_prob:.0f}%</strong></div>
                      </div></div>""",unsafe_allow_html=True)

            h2h=results[((results["home_team"]==home)&(results["away_team"]==away))|
                        ((results["home_team"]==away)&(results["away_team"]==home))]
            if not h2h.empty:
                st.markdown("<br>",unsafe_allow_html=True)
                st.markdown(f'<div class="section-label">{t["quick_h2h"]}</div>',unsafe_allow_html=True)
                def tr(row,tm_): return "W" if (row["home_team"]==tm_ and row["result"]=="H") or (row["away_team"]==tm_ and row["result"]=="A") else ("D" if row["result"]=="D" else "L")
                hw_w=(h2h.apply(lambda r:tr(r,home),axis=1)=="W").sum()
                aw_w=(h2h.apply(lambda r:tr(r,away),axis=1)=="W").sum()
                draws=(h2h.apply(lambda r:tr(r,home),axis=1)=="D").sum()
                hc1,hc2,hc3,hc4=st.columns(4)
                hc1.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{GREEN}">{hw_w}</div><div class="h2hlbl">{tn(home)}</div></div>',unsafe_allow_html=True)
                hc2.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{GOLD}">{draws}</div><div class="h2hlbl">{t["draws"]}</div></div>',unsafe_allow_html=True)
                hc3.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{BLUE}">{aw_w}</div><div class="h2hlbl">{tn(away)}</div></div>',unsafe_allow_html=True)
                hc4.markdown(f'<div class="h2hbox"><div class="h2hnum">{len(h2h)}</div><div class="h2hlbl">{t["total"]}</div></div>',unsafe_allow_html=True)

    github_box("gh_default")


# ════════════════════════════════════════════════════
# TAB 2 — BEAT THE MODEL
# ════════════════════════════════════════════════════
with tab2:
    st.markdown(f'<div class="section-label">{t["btm_question"]}</div>', unsafe_allow_html=True)
    st.caption(t["btm_caption"])

    if "btm_human_score" not in st.session_state:
        st.session_state.btm_human_score = 0
        st.session_state.btm_model_score = 0
        st.session_state.btm_rounds = 0
        st.session_state.btm_match = None
        st.session_state.btm_revealed = False

    def new_matchup():
        st.session_state.btm_match = features_df.sample(1).iloc[0]
        st.session_state.btm_revealed = False

    sc1, sc2, sc3 = st.columns(3)
    sc1.markdown(f'<div style="text-align:center"><span class="score-pill" style="background:#0f2e0f;color:{GREEN}">{t["you"]}: {st.session_state.btm_human_score}</span></div>', unsafe_allow_html=True)
    sc2.markdown(f'<div style="text-align:center;color:{MUTED};padding-top:8px">{st.session_state.btm_rounds} {t["rounds_played"]}</div>', unsafe_allow_html=True)
    sc3.markdown(f'<div style="text-align:center"><span class="score-pill" style="background:#0f1e2e;color:{BLUE}">{t["model"]}: {st.session_state.btm_model_score}</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.btm_match is None:
        new_matchup()

    m = st.session_state.btm_match
    st.markdown(f"""
    <div class="vs-card cut-corner">
      <div style="color:{MUTED};font-size:.75rem;text-transform:uppercase;letter-spacing:.08em">{m['season']} · {t['gameweek']} {int(m['gameweek'])}</div>
      <div class="matchup{ar_cls}" style="font-family:'Anton',sans-serif;text-transform:uppercase;font-size:1.7rem;font-weight:400;margin:.6rem 0">{tn(m['home_team'])} <span style="color:{MUTED};font-family:'IBM Plex Sans',sans-serif;text-transform:none">{t['vs'].lower() if lang=='en' else t['vs']}</span> {tn(m['away_team'])}</div>
      <div style="color:{MUTED};font-size:.8rem">{t['score_hidden']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if not st.session_state.btm_revealed:
        g1, g2, g3 = st.columns(3)
        guess = None
        if g1.button(f"🏠 {tn(m['home_team'])} {t['win']}", use_container_width=True, key="guess_h"):
            guess = "H"
        if g2.button(f"🤝 {t['draw']}", use_container_width=True, key="guess_d"):
            guess = "D"
        if g3.button(f"✈️ {tn(m['away_team'])} {t['win']}", use_container_width=True, key="guess_a"):
            guess = "A"

        if guess is not None:
            X = pd.DataFrame([m[feature_cols]], columns=feature_cols)
            proba = model.predict_proba(X)[0]
            model_pick = ["H", "D", "A"][int(np.argmax(proba))]
            actual = m["result"]

            st.session_state.btm_rounds += 1
            human_correct = guess == actual
            model_correct = model_pick == actual
            if human_correct: st.session_state.btm_human_score += 1
            if model_correct: st.session_state.btm_model_score += 1

            st.session_state.btm_last = {
                "guess": guess, "model_pick": model_pick, "actual": actual,
                "proba": proba, "human_correct": human_correct, "model_correct": model_correct,
            }
            st.session_state.btm_revealed = True
            st.rerun()

    else:
        last = st.session_state.btm_last
        label_map = {"H": f"{tn(m['home_team'])} {t['win']}", "D": t["draw"], "A": f"{tn(m['away_team'])} {t['win']}"}

        st.markdown(f"""
        <div class="vs-card cut-corner" style="border-color:{GOLD}">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:1.3rem;font-weight:700">{t['final_score']}: {m['score']}</div>
          <div style="color:{GOLD};font-weight:700;margin-top:.3rem">{t['actual_result']}: {label_map[last['actual']]}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        rc1, rc2 = st.columns(2)
        with rc1:
            icon = "✅" if last["human_correct"] else "❌"
            st.markdown(f'<div class="card" style="text-align:center"><div style="font-size:.75rem;color:{MUTED};text-transform:uppercase">{t["your_guess"]}</div><div style="font-size:1.2rem;font-weight:700;margin-top:.3rem">{icon} {label_map[last["guess"]]}</div></div>', unsafe_allow_html=True)
        with rc2:
            icon2 = "✅" if last["model_correct"] else "❌"
            st.markdown(f'<div class="card" style="text-align:center"><div style="font-size:.75rem;color:{MUTED};text-transform:uppercase">{t["model_predicted"]}</div><div style="font-size:1.2rem;font-weight:700;margin-top:.3rem">{icon2} {label_map[last["model_pick"]]} <span style="color:{MUTED};font-size:.8rem">({max(last["proba"])*100:.0f}% {t["confident"]})</span></div></div>', unsafe_allow_html=True)

        if last["human_correct"] and not last["model_correct"]:
            st.success(t["beat_model_msg"]); st.balloons()
        elif last["model_correct"] and not last["human_correct"]:
            st.info(t["model_got_it"])
        elif last["human_correct"] and last["model_correct"]:
            st.info(t["both_correct"])
        else:
            st.warning(t["tough_one"])

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(t["next_matchup"], use_container_width=True):
            new_matchup(); st.rerun()

    if st.session_state.btm_rounds >= 3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(t["reset_score"], use_container_width=False):
            st.session_state.btm_human_score = 0
            st.session_state.btm_model_score = 0
            st.session_state.btm_rounds = 0
            new_matchup(); st.rerun()

    github_box("gh_btm")


# ════════════════════════════════════════════════════
# TAB 3 — NEXT SEASON FORECAST
# ════════════════════════════════════════════════════
with tab3:
    champ_chance=title_pct.get(champion,0)
    st.markdown(f"""<div class="champ cut-corner">
      <div style="font-size:3rem">🏆</div>
      <div class="cname{ar_cls}">{tn(champion)}</div>
      <div class="csub">{t['most_likely_champ']}{avg_pts.iloc[0]:.1f}{t['avg_pts_word']}{champ_chance:.0f}{t['win_prob_word']}<br>{t['based_on_30']}</div>
    </div>""",unsafe_allow_html=True)

    ct,cc=st.columns([1,1])
    with ct:
        st.markdown(f'<div class="section-label">{t["predicted_table"]}</div>',unsafe_allow_html=True)
        n=len(avg_pts)
        for i,(team,pts) in enumerate(avg_pts.items(),1):
            border=(f"border-left:3px solid {GOLD}" if i==1 else
                    f"border-left:3px solid {GREEN}" if i<=4 else
                    f"border-left:3px solid {BLUE}" if i<=6 else
                    (f"border-left:3px solid {RED}" if i>=n-2 else ""))
            bg=("#2a1f00" if i==1 else "#0f2e0f" if i<=4 else "#0f1e2e" if i<=6 else ("#1a0000" if i>=n-2 else CARD))
            col=GOLD if i==1 else GREEN if i<=4 else BLUE if i<=6 else (RED if i>=n-2 else MUTED)
            pct_bar=title_pct.get(team,0)
            pct_txt=f' <span style="font-size:.7rem;color:{GREEN}">{pct_bar:.0f}% {t["title_word"]}</span>' if pct_bar>=3 else ""
            st.markdown(f"""<div class="srow" style="{border}">
              <div class="spos {'g' if i<=3 else ''}">{i}</div>
              <div class="sname">{tn(team)}{pct_txt}</div>
              <div class="spts" style="background:{bg};color:{col}">{pts:.1f}</div>
            </div>""",unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:.67rem;color:{MUTED};margin-top:.5rem">{t["legend_zones"]}</div>',unsafe_allow_html=True)

    with cc:
        st.markdown(f'<div class="section-label">{t["points_pred"]}</div>',unsafe_allow_html=True)
        top=avg_pts.head(10)
        bar_colors=[GOLD if i==0 else GREEN if i<4 else BLUE if i<6 else "#444" for i in range(len(top))]
        fig_pts = dark_fig("Avg Predicted Points", height=420)
        fig_pts.add_trace(go.Bar(
            x=top.values, y=[tn(t_) for t_ in top.index], orientation="h",
            marker_color=bar_colors, text=[f"{v:.1f}" for v in top.values],
            textposition="outside", textfont=dict(color=WHITE, size=11),
            hovertemplate="%{y}: %{x:.1f} pts<extra></extra>",
        ))
        fig_pts.update_layout(yaxis=dict(autorange="reversed", tickfont=dict(color=WHITE, size=10)),
                               xaxis=dict(title="Avg Predicted Points", range=[0, max(top.values)*1.2]),
                               showlegend=False, margin=dict(l=10,r=60,t=40,b=10))
        st.plotly_chart(fig_pts, use_container_width=True, config={"displayModeBar": False})

        st.markdown(f'<div class="section-label" style="margin-top:1rem">{t["title_race_prob"]}</div>',unsafe_allow_html=True)
        top5_pct=title_pct[title_pct>0].head(6)
        if not top5_pct.empty:
            pie_colors=[GOLD,GREEN,BLUE,"#FF8C42",PURPLE,"#FF5A5F"][:len(top5_pct)]
            fig_pie = go.Figure(go.Pie(
                labels=[tn(t_) for t_ in top5_pct.index], values=top5_pct.values,
                marker=dict(colors=pie_colors, line=dict(color=DARK, width=2)),
                textfont=dict(color=WHITE, size=11), hole=0.35,
                hovertemplate="%{label}: %{value:.0f}%<extra></extra>",
            ))
            fig_pie.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD, height=260,
                legend=dict(bgcolor=CARD, font=dict(color=WHITE)),
                hoverlabel=dict(bgcolor=CARD, font_color=WHITE),
                margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

    st.divider()
    st.markdown(f'<div class="section-label">{t["live_walkthrough"]}</div>',unsafe_allow_html=True)
    st.caption(t["walkthrough_caption"])
    if st.button(t["run_sim_btn"], use_container_width=True):
        with st.spinner(t["simulating"]):
            import random as _r; _r.seed(99); np.random.seed(99)
            fixtures=[(h,a) for h in teams for a in teams if h!=a]; _r.shuffle(fixtures)
            gameweeks=[fixtures[i*9:(i+1)*9] for i in range(34)]
            form2={}
            for _,row in latest_form.iterrows():
                form2[row["team"]]={k:row[k] for k in ["form_points","form_scored","form_conceded","form_win_rate"]}
            table2={tm_:0 for tm_ in teams}; alpha=0.25
            pts_history={tm_:[] for tm_ in teams}

            def form2_df():
                return pd.DataFrame([{"team":tm_, **v} for tm_,v in form2.items()])

            for gw,matches in enumerate(gameweeks):
                for home2,away2 in matches:
                    if home2 not in form2 or away2 not in form2: continue
                    feat2 = build_feature_row(home2, away2, form2_df(), le_home, le_away,
                                               team_features, feature_cols)
                    if feat2 is None: continue
                    proba2=model.predict_proba(feat2)[0]
                    outcome2=np.random.choice(["H","D","A"],p=proba2)
                    hf2,af2=form2[home2],form2[away2]
                    avg_h2=max(0.5,hf2["form_scored"]*0.85+af2["form_conceded"]*0.15)
                    avg_a2=max(0.5,af2["form_scored"]*0.85+hf2["form_conceded"]*0.15)
                    hg2=int(np.random.poisson(avg_h2)); ag2=int(np.random.poisson(avg_a2))
                    if outcome2=="H" and hg2<=ag2: hg2=ag2+1
                    elif outcome2=="A" and ag2<=hg2: ag2=hg2+1
                    elif outcome2=="D": ag2=hg2
                    if outcome2=="H": table2[home2]+=3; h_p2,a_p2,h_w2,a_w2=3,0,1,0
                    elif outcome2=="A": table2[away2]+=3; h_p2,a_p2,h_w2,a_w2=0,3,0,1
                    else: table2[home2]+=1;table2[away2]+=1; h_p2,a_p2,h_w2,a_w2=1,1,0,0
                    for t2,p2,s2,c2w,w2 in [(home2,h_p2,hg2,ag2,h_w2),(away2,a_p2,ag2,hg2,a_w2)]:
                        form2[t2]["form_points"]=(1-alpha)*form2[t2]["form_points"]+alpha*p2
                        form2[t2]["form_scored"]=(1-alpha)*form2[t2]["form_scored"]+alpha*s2
                        form2[t2]["form_conceded"]=(1-alpha)*form2[t2]["form_conceded"]+alpha*c2w
                        form2[t2]["form_win_rate"]=(1-alpha)*form2[t2]["form_win_rate"]+alpha*w2
                for t2 in teams: pts_history[t2].append(table2.get(t2,0))

        final_winner=max(table2,key=table2.get)
        st.success(t["sim_champ_msg"].format(team=tn(final_winner), pts=table2[final_winner]))
        top6=[tm_ for tm_,_ in sorted(table2.items(),key=lambda x:-x[1])[:6]]
        colors_race=[GOLD,GREEN,BLUE,"#FF8C42",PURPLE,"#FF5A5F"]
        fig_race = dark_fig("Title Race — Points Accumulation (top 6)", height=400)
        for i,tm_ in enumerate(top6):
            fig_race.add_trace(go.Scatter(
                x=list(range(1,35)), y=pts_history[tm_], name=tn(tm_),
                line=dict(color=colors_race[i], width=2.5),
                mode="lines", hovertemplate=f"GW %{{x}} · {tn(tm_)}: %{{y}} pts<extra></extra>",
            ))
        fig_race.update_layout(xaxis_title="Gameweek", yaxis_title="Points",
                                legend=dict(bgcolor=CARD, font=dict(color=WHITE)))
        st.plotly_chart(fig_race, use_container_width=True, config={"displayModeBar": False})

    github_box("gh_sim")


# ════════════════════════════════════════════════════
# TAB 4 — HEAD TO HEAD
# ════════════════════════════════════════════════════
with tab4:
    st.markdown(f'<div class="section-label">{t["all_time_h2h"]}</div>',unsafe_allow_html=True)
    all_t_ever=sorted(pd.concat([results["home_team"],results["away_team"]]).unique())
    hc1,hc2=st.columns(2)
    with hc1: h2h_a=st.selectbox(t["team_a"],all_t_ever,index=0,format_func=tn)
    with hc2: h2h_b=st.selectbox(t["team_b"],[x for x in all_t_ever if x!=h2h_a],index=0,format_func=tn)
    h2h_df=results[((results["home_team"]==h2h_a)&(results["away_team"]==h2h_b))|
                   ((results["home_team"]==h2h_b)&(results["away_team"]==h2h_a))].copy()
    if h2h_df.empty:
        st.warning(t["no_h2h"])
    else:
        def tr2(row,team): return "W" if (row["home_team"]==team and row["result"]=="H") or (row["away_team"]==team and row["result"]=="A") else ("D" if row["result"]=="D" else "L")
        a_wins=(h2h_df.apply(lambda r:tr2(r,h2h_a),axis=1)=="W").sum()
        b_wins=(h2h_df.apply(lambda r:tr2(r,h2h_b),axis=1)=="W").sum()
        draws=(h2h_df.apply(lambda r:tr2(r,h2h_a),axis=1)=="D").sum()
        total=len(h2h_df)
        g_a=int(h2h_df.apply(lambda r:r["home_goals"] if r["home_team"]==h2h_a else r["away_goals"],axis=1).sum())
        g_b=int(h2h_df.apply(lambda r:r["home_goals"] if r["home_team"]==h2h_b else r["away_goals"],axis=1).sum())
        m1,m2,m3,m4,m5=st.columns(5)
        m1.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{GREEN}">{a_wins}</div><div class="h2hlbl">{tn(h2h_a)}</div></div>',unsafe_allow_html=True)
        m2.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{GOLD}">{draws}</div><div class="h2hlbl">{t["draws"]}</div></div>',unsafe_allow_html=True)
        m3.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{BLUE}">{b_wins}</div><div class="h2hlbl">{tn(h2h_b)}</div></div>',unsafe_allow_html=True)
        m4.markdown(f'<div class="h2hbox"><div class="h2hnum">{g_a}–{g_b}</div><div class="h2hlbl">{t["goals"]}</div></div>',unsafe_allow_html=True)
        m5.markdown(f'<div class="h2hbox"><div class="h2hnum">{total}</div><div class="h2hlbl">{t["matches"]}</div></div>',unsafe_allow_html=True)
        st.markdown("<br>",unsafe_allow_html=True)
        pc1,pc2=st.columns(2)
        with pc1:
            fig_ws = go.Figure(go.Pie(
                labels=[tn(h2h_a), t["draws"], tn(h2h_b)], values=[a_wins, draws, b_wins],
                marker=dict(colors=[GREEN,GOLD,BLUE], line=dict(color=DARK, width=2)),
                textfont=dict(color=WHITE), hole=0.3,
                hovertemplate="%{label}: %{value} wins<extra></extra>",
            ))
            fig_ws.update_layout(paper_bgcolor=CARD, height=280, margin=dict(l=0,r=0,t=30,b=0),
                title=dict(text=t["win_share"], font=dict(color=WHITE, size=12)),
                legend=dict(bgcolor=CARD, font=dict(color=WHITE)),
                hoverlabel=dict(bgcolor=CARD, font_color=WHITE))
            st.plotly_chart(fig_ws, use_container_width=True, config={"displayModeBar": False})
        with pc2:
            seasons_p=sorted(h2h_df["season"].unique())
            g_by_s=[h2h_df[h2h_df["season"]==s]["total_goals"].sum() for s in seasons_p]
            fig_gs = dark_fig(t["goals_per_season"], height=280)
            fig_gs.add_trace(go.Bar(x=[s[:4] for s in seasons_p], y=g_by_s, marker_color=GREEN,
                hovertemplate="%{x}: %{y} goals<extra></extra>"))
            fig_gs.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Goals", showlegend=False)
            st.plotly_chart(fig_gs, use_container_width=True, config={"displayModeBar": False})
        st.markdown(f'<div class="section-label" style="margin-top:1rem">{t["next_meeting"]}</div>',unsafe_allow_html=True)
        pr_c1,pr_c2=st.columns(2)
        for col,ht,at in [(pr_c1,h2h_a,h2h_b),(pr_c2,h2h_b,h2h_a)]:
            p=predict_match(ht,at)
            if p is not None:
                with col:
                    st.markdown(f"**{tn(ht)} (H) {t['vs']} {tn(at)} (A)**")
                    fig_pb = go.Figure()
                    fig_pb.add_trace(go.Bar(x=[p[0]], y=[""], orientation="h", name=f"{tn(ht)} Win", marker_color=GREEN, hovertemplate=f"{tn(ht)} Win: {p[0]*100:.0f}%<extra></extra>"))
                    fig_pb.add_trace(go.Bar(x=[p[1]], y=[""], orientation="h", name=t["draw"], marker_color=GOLD, hovertemplate=f"{t['draw']}: {p[1]*100:.0f}%<extra></extra>"))
                    fig_pb.add_trace(go.Bar(x=[p[2]], y=[""], orientation="h", name=f"{tn(at)} Win", marker_color=BLUE, hovertemplate=f"{tn(at)} Win: {p[2]*100:.0f}%<extra></extra>"))
                    fig_pb.update_layout(barmode="stack", paper_bgcolor=DARK, plot_bgcolor=DARK,
                        showlegend=False, xaxis=dict(visible=False, range=[0,1]),
                        yaxis=dict(visible=False), margin=dict(l=0,r=0,t=0,b=0), height=50,
                        hoverlabel=dict(bgcolor=CARD, font_color=WHITE))
                    st.plotly_chart(fig_pb, use_container_width=True, config={"displayModeBar": False})
                    st.caption(f"🟢 {p[0]*100:.0f}%  🟡 {p[1]*100:.0f}%  🔵 {p[2]*100:.0f}%")
        st.markdown(f'<div class="section-label" style="margin-top:1rem">{t["match_history"]}</div>',unsafe_allow_html=True)
        hist = h2h_df.sort_values("season",ascending=False)[["season","home_team","score","away_team","city"]].reset_index(drop=True)
        st.dataframe(localize_df(hist),use_container_width=True,hide_index=True)
    github_box("gh_h2h")


# ════════════════════════════════════════════════════
# TAB 5 — TEAM PROFILE (+ Team Identity)
# ════════════════════════════════════════════════════
with tab5:
    all_t2=sorted(pd.concat([results["home_team"],results["away_team"]]).unique())
    sel_team=st.selectbox(t["select_team"],all_t2,index=0,format_func=tn)

    headline_id, bullet_ids = get_team_identity(sel_team)
    h_emoji, h_title, h_desc = trait_text(headline_id, lang)
    chips_html = ""
    for bid in bullet_ids:
        b_emoji, b_title, _ = trait_text(bid, lang)
        chips_html += f'<span class="trait-chip">{b_emoji} {b_title}</span>'

    st.markdown(f"""
    <div class="identity-card">
      <div style="color:{MUTED};font-size:.7rem;text-transform:uppercase;letter-spacing:.1em">{t['team_dna_card']}</div>
      <div class="identity-headline{ar_cls}">{h_emoji} {h_title}</div>
      <div class="identity-sub">{h_desc}</div>
      {chips_html}
    </div>
    """, unsafe_allow_html=True)

    tm_all=results[(results["home_team"]==sel_team)|(results["away_team"]==sel_team)]
    def get_r(row,tm_): return "W" if (row["home_team"]==tm_ and row["result"]=="H") or (row["away_team"]==tm_ and row["result"]=="A") else ("D" if row["result"]=="D" else "L")
    tm_res=tm_all.apply(lambda r:get_r(r,sel_team),axis=1)
    total_w=(tm_res=="W").sum(); total_d=(tm_res=="D").sum(); total_l=(tm_res=="L").sum()
    gf=int(tm_all.apply(lambda r:r["home_goals"] if r["home_team"]==sel_team else r["away_goals"],axis=1).sum())
    ga=int(tm_all.apply(lambda r:r["away_goals"] if r["home_team"]==sel_team else r["home_goals"],axis=1).sum())
    t_titles=titles.get(sel_team,0); t_streak=win_streaks.get(sel_team,0)
    seasons_p2=sorted(tm_all["season"].unique())
    p1,p2,p3,p4,p5,p6=st.columns(6)
    p1.metric(t["matches"],len(tm_all)); p2.metric(t["wins"],total_w); p3.metric(t["draws"],total_d)
    p4.metric(t["losses"],total_l); p5.metric(t["goals_fa"],f"{gf}/{ga}"); p6.metric(f"{t['titles_lbl']} 🏆",t_titles)
    next_chance=title_pct.get(sel_team,0)
    st.markdown(f'<div style="margin:.5rem 0"><span class="badge badge-gold">{t["best_streak"]}: {t_streak}</span> <span class="badge">{t["win_rate"]}: {total_w/len(tm_all)*100:.0f}%</span> <span class="badge">{t["next_title_chance"]}: {next_chance:.0f}%</span></div>',unsafe_allow_html=True)
    pts_by_s=[team_pts_in_season(sel_team,s) for s in seasons_p2]
    xlbls = [s[:4] for s in seasons_p2]
    # Trophy annotation text
    trophy_text = ["🏆" if title_map.get(s)==sel_team else "" for s in seasons_p2]
    fig_pts5 = dark_fig(f"{tn(sel_team)} {t['pts_per_season']}", height=300)
    fig_pts5.add_trace(go.Scatter(
        x=xlbls, y=pts_by_s, mode="lines+markers+text",
        line=dict(color=GREEN, width=2.5), marker=dict(size=6, color=GREEN),
        fill="tozeroy", fillcolor=f"rgba(31,203,130,0.12)",
        text=trophy_text, textposition="top center", textfont=dict(size=14),
        hovertemplate="%{x}: %{y} pts<extra></extra>",
    ))
    fig_pts5.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Points", showlegend=False)
    st.plotly_chart(fig_pts5, use_container_width=True, config={"displayModeBar": False})

    rc1,rc2=st.columns(2)
    with rc1:
        s_wins=[len(tm_all[tm_all["season"]==s].apply(lambda r:get_r(r,sel_team),axis=1)[lambda x:x=="W"]) for s in seasons_p2]
        s_draws=[len(tm_all[tm_all["season"]==s].apply(lambda r:get_r(r,sel_team),axis=1)[lambda x:x=="D"]) for s in seasons_p2]
        s_loss=[len(tm_all[tm_all["season"]==s].apply(lambda r:get_r(r,sel_team),axis=1)[lambda x:x=="L"]) for s in seasons_p2]
        fig_wdl = dark_fig("W/D/L by Season", height=280)
        fig_wdl.add_trace(go.Bar(x=xlbls, y=s_wins, name="W", marker_color=GREEN, hovertemplate="%{x} Wins: %{y}<extra></extra>"))
        fig_wdl.add_trace(go.Bar(x=xlbls, y=s_draws, name="D", marker_color=GOLD, hovertemplate="%{x} Draws: %{y}<extra></extra>"))
        fig_wdl.add_trace(go.Bar(x=xlbls, y=s_loss, name="L", marker_color=RED, hovertemplate="%{x} Losses: %{y}<extra></extra>"))
        fig_wdl.update_layout(barmode="stack", xaxis=dict(tickangle=-45), showlegend=True)
        st.plotly_chart(fig_wdl, use_container_width=True, config={"displayModeBar": False})
    with rc2:
        gf_s=[int(tm_all[tm_all["season"]==s].apply(lambda r:r["home_goals"] if r["home_team"]==sel_team else r["away_goals"],axis=1).sum()) for s in seasons_p2]
        ga_s=[int(tm_all[tm_all["season"]==s].apply(lambda r:r["away_goals"] if r["home_team"]==sel_team else r["home_goals"],axis=1).sum()) for s in seasons_p2]
        fig_ga = dark_fig("Goals Scored vs Conceded", height=280)
        fig_ga.add_trace(go.Scatter(x=xlbls, y=gf_s, name="Scored", line=dict(color=GREEN, width=2),
            mode="lines+markers", fill="tonexty" if False else None,
            hovertemplate="%{x} Scored: %{y}<extra></extra>"))
        fig_ga.add_trace(go.Scatter(x=xlbls, y=ga_s, name="Conceded", line=dict(color=RED, width=2),
            mode="lines+markers", hovertemplate="%{x} Conceded: %{y}<extra></extra>"))
        fig_ga.update_layout(xaxis=dict(tickangle=-45), showlegend=True)
        st.plotly_chart(fig_ga, use_container_width=True, config={"displayModeBar": False})
    bw=tm_all.copy()
    bw["gf2"]=bw.apply(lambda r:r["home_goals"] if r["home_team"]==sel_team else r["away_goals"],axis=1)
    bw["ga2"]=bw.apply(lambda r:r["away_goals"] if r["home_team"]==sel_team else r["home_goals"],axis=1)
    bw["gd2"]=bw["gf2"]-bw["ga2"]
    bc1,bc2=st.columns(2)
    with bc1:
        st.markdown(f'<div class="section-label">{t["biggest_wins"]}</div>',unsafe_allow_html=True)
        bwd = bw[bw["gd2"]>0].nlargest(5,"gd2")[["season","home_team","score","away_team"]].reset_index(drop=True)
        st.dataframe(localize_df(bwd),use_container_width=True,hide_index=True)
    with bc2:
        st.markdown(f'<div class="section-label">{t["worst_defeats"]}</div>',unsafe_allow_html=True)
        bld = bw[bw["gd2"]<0].nsmallest(5,"gd2")[["season","home_team","score","away_team"]].reset_index(drop=True)
        st.dataframe(localize_df(bld),use_container_width=True,hide_index=True)
    github_box("gh_profile")


# ════════════════════════════════════════════════════
# TAB 6 — ALL-TIME RECORDS
# ════════════════════════════════════════════════════
with tab6:
    st.markdown(f'<div class="section-label">{t["all_time_records"]}</div>',unsafe_allow_html=True)
    rc1,rc2,rc3=st.columns(3)
    with rc1:
        st.markdown(f"**{t['title_winners']}**")
        for team,cnt in titles.most_common():
            st.markdown(f'<div class="reccard"><div class="rtitle">{tn(team)}</div><div class="rval" style="color:{"#C9A84C" if cnt>=4 else GREEN}">{"🏆"*cnt} {cnt}</div></div>',unsafe_allow_html=True)
    with rc2:
        st.markdown(f"**{t['win_streaks']}**")
        for team,streak in sorted(win_streaks.items(),key=lambda x:-x[1])[:8]:
            st.markdown(f'<div class="reccard"><div class="rtitle">{tn(team)}</div><div class="rval">{streak} {t["consec_wins"]}</div></div>',unsafe_allow_html=True)
    with rc3:
        st.markdown(f"**{t['most_goals_alltime']}**")
        for i,(team,goals) in enumerate(total_goals_all.head(8).items()):
            st.markdown(f'<div class="reccard"><div class="rtitle">{tn(team)}</div><div class="rval" style="color:{GOLD if i==0 else WHITE}">{int(goals)} {t["goals_word"]}</div></div>',unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    st.markdown(f'<div class="section-label">{t["highest_scoring"]}</div>',unsafe_allow_html=True)
    top10=results.nlargest(10,"total_goals")[["season","home_team","score","away_team","total_goals","city"]].reset_index(drop=True)
    top10.index+=1; st.dataframe(localize_df(top10),use_container_width=True)
    st.markdown(f'<div class="section-label" style="margin-top:1rem">{t["season_champs"]}</div>',unsafe_allow_html=True)
    champ_rows=[]
    for season in sorted(results["season"].unique()):
        s=results[results["season"]==season]; pts={}
        for _,r in s.iterrows():
            h,a=r["home_team"],r["away_team"]; pts.setdefault(h,0);pts.setdefault(a,0)
            if r["result"]=="H":pts[h]+=3
            elif r["result"]=="A":pts[a]+=3
            else:pts[h]+=1;pts[a]+=1
        winner=max(pts,key=pts.get); top2=sorted(pts.items(),key=lambda x:-x[1])[:2]
        margin=top2[0][1]-top2[1][1] if len(top2)>1 else 0
        champ_rows.append({"Season":season,"Champion":winner,"Points":pts[winner],"Winning Margin (pts)":margin})
    st.dataframe(localize_df(pd.DataFrame(champ_rows)),use_container_width=True,hide_index=True)
    st.markdown(f'<div class="section-label" style="margin-top:1rem">{t["peak_attendance"]}</div>',unsafe_allow_html=True)
    att_df=results.dropna(subset=["attendance"]).nlargest(10,"attendance")[["season","home_team","score","away_team","venue","attendance"]].reset_index(drop=True)
    att_df["attendance"]=att_df["attendance"].astype(int); st.dataframe(localize_df(att_df),use_container_width=True,hide_index=True)
    github_box("gh_records")


# ════════════════════════════════════════════════════
# TAB 7 — ANALYTICS
# ════════════════════════════════════════════════════
with tab7:
    a1,a2=st.columns(2)
    with a1:
        avg_g=results.groupby("season")["total_goals"].mean()
        fig_ag = dark_fig("Goals per Match by Season", height=300)
        fig_ag.add_trace(go.Scatter(x=[s[:4] for s in avg_g.index], y=avg_g.values,
            mode="lines+markers", line=dict(color=GREEN, width=2.5), marker=dict(size=6),
            fill="tozeroy", fillcolor="rgba(31,203,130,0.12)",
            hovertemplate="%{x}: %{y:.2f} goals/match<extra></extra>"))
        fig_ag.add_hline(y=avg_g.mean(), line=dict(color=GOLD, dash="dash", width=1.2),
            annotation_text="avg", annotation_font_color=GOLD)
        fig_ag.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Avg Goals/Match", showlegend=False)
        st.plotly_chart(fig_ag, use_container_width=True, config={"displayModeBar": False})
    with a2:
        h_r=results.groupby("season").apply(lambda x:(x["result"]=="H").mean())
        a_r=results.groupby("season").apply(lambda x:(x["result"]=="A").mean())
        d_r=results.groupby("season").apply(lambda x:(x["result"]=="D").mean())
        xlbls7=[s[:4] for s in h_r.index]
        fig_har = dark_fig("Home / Away / Draw Rates Over Time", height=300)
        fig_har.add_trace(go.Scatter(x=xlbls7, y=h_r.values, name="Home Win", line=dict(color=GREEN, width=2), hovertemplate="%{x} Home: %{y:.0%}<extra></extra>"))
        fig_har.add_trace(go.Scatter(x=xlbls7, y=a_r.values, name="Away Win", line=dict(color=BLUE, width=2), hovertemplate="%{x} Away: %{y:.0%}<extra></extra>"))
        fig_har.add_trace(go.Scatter(x=xlbls7, y=d_r.values, name="Draw", line=dict(color=GOLD, width=2), hovertemplate="%{x} Draw: %{y:.0%}<extra></extra>"))
        fig_har.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Rate")
        st.plotly_chart(fig_har, use_container_width=True, config={"displayModeBar": False})
    b1,b2=st.columns(2)
    with b1:
        gw_g=results.groupby("gameweek")["total_goals"].mean()
        gw_clrs=[GOLD if v==gw_g.max() else GREEN for v in gw_g.values]
        fig_gw = dark_fig("Goals by Gameweek (Avg All Seasons)", height=300)
        fig_gw.add_trace(go.Bar(x=list(gw_g.index), y=gw_g.values, marker_color=gw_clrs,
            hovertemplate="GW %{x}: %{y:.2f} goals<extra></extra>"))
        fig_gw.add_hline(y=gw_g.mean(), line=dict(color=WHITE, dash="dash", width=1), opacity=0.4)
        fig_gw.update_layout(xaxis_title="Gameweek", yaxis_title="Avg Goals", showlegend=False)
        st.plotly_chart(fig_gw, use_container_width=True, config={"displayModeBar": False})
    with b2:
        att_by_s=results.dropna(subset=["attendance"]).groupby("season")["attendance"].mean()
        att_text=["⚠️ COVID" if s=="2020/21" else "" for s in att_by_s.index]
        fig_att = dark_fig("Attendance by Season", height=300)
        fig_att.add_trace(go.Bar(x=[s[:4] for s in att_by_s.index], y=att_by_s.values,
            marker_color=BLUE, text=att_text, textposition="outside", textfont=dict(color=RED, size=10),
            hovertemplate="%{x}: %{y:,.0f} avg attendance<extra></extra>"))
        fig_att.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Avg Attendance", showlegend=False)
        st.plotly_chart(fig_att, use_container_width=True, config={"displayModeBar": False})
    st.divider()
    st.markdown(f'<div class="section-label">{t["season_drilldown"]}</div>',unsafe_allow_html=True)
    sel_s=st.select_slider(t["season_word"],options=sorted(results["season"].unique()),value=latest_season)
    sd=results[results["season"]==sel_s]
    d1,d2,d3,d4,d5=st.columns(5)
    d1.metric(t["matches"],len(sd)); d2.metric(t["goals"],int(sd["total_goals"].sum()))
    d3.metric(t["avg_goals"],f"{sd['total_goals'].mean():.2f}"); d4.metric(t["home_win_pct"],f"{(sd['result']=='H').mean()*100:.0f}%")
    d5.metric(t["champion_word"],tn(title_map.get(sel_s,"TBD")))
    tg=(sd.groupby("home_team")["home_goals"].sum().add(sd.groupby("away_team")["away_goals"].sum(),fill_value=0)).sort_values(ascending=False)
    tg_clrs=[GOLD if i==0 else GREEN for i in range(len(tg))]
    fig_tg = dark_fig(f"Goals per Team — {sel_s}", height=300)
    fig_tg.add_trace(go.Bar(x=[tn(t_) for t_ in tg.index], y=tg.values, marker_color=tg_clrs,
        hovertemplate="%{x}: %{y} goals<extra></extra>"))
    fig_tg.update_layout(xaxis=dict(tickangle=-45), showlegend=False)
    st.plotly_chart(fig_tg, use_container_width=True, config={"displayModeBar": False})
    github_box("gh_analytics")


# ════════════════════════════════════════════════════
# TAB 8 — SQUAD DNA
# ════════════════════════════════════════════════════
with tab8:
    dna_tab_label = t["tab8"]
    st.markdown(f'<div class="section-label">{"هوية التشكيلة" if lang=="ar" else "Squad Composition · Age · Turnover · Nationality"}</div>', unsafe_allow_html=True)

    # ── League-wide age comparison chart ────────────────
    snap = get_all_teams_age_snapshot()
    if not snap.empty:
        age_colors = [GREEN if z < -1 else RED if z > 1 else GOLD for z in snap["z_score"]]
        fig_age = dark_fig("Current Squad Age by Team  (🟢 Young  🟡 Average  🔴 Ageing)", height=420)
        fig_age.add_trace(go.Bar(
            x=snap["avg_age"], y=[tn(t_) for t_ in snap["team"]], orientation="h",
            marker_color=age_colors,
            text=[f"{v:.1f}" for v in snap["avg_age"]], textposition="outside",
            textfont=dict(color=WHITE, size=10),
            customdata=snap[["pct_saudi","squad_size"]].values,
            hovertemplate="%{y}<br>Avg Age: %{x:.1f}<br>Saudi: %{customdata[0]:.0f}%<br>Squad size: %{customdata[1]}<extra></extra>",
        ))
        fig_age.add_vline(x=snap["avg_age"].mean(), line=dict(color=WHITE, dash="dash", width=1), opacity=0.4)
        fig_age.update_layout(
            xaxis=dict(title="Average Squad Age", range=[snap["avg_age"].min()-0.8, snap["avg_age"].max()+1.4]),
            yaxis=dict(tickfont=dict(color=WHITE, size=10)), showlegend=False,
        )
        st.plotly_chart(fig_age, use_container_width=True, config={"displayModeBar": False})
        st.markdown(f'<div style="font-size:.7rem;color:{MUTED};margin-top:-.3rem">League average: {snap["avg_age"].mean():.1f} yrs &nbsp;|&nbsp; Hover for Saudi % &amp; squad size &nbsp;|&nbsp; Ages corrected per historical season</div>', unsafe_allow_html=True)

    st.divider()

    # ── Per-team deep dive ────────────────────────────────
    all_t_dna = sorted(snap["team"].unique()) if not snap.empty else sorted(teams)
    sel_dna = st.selectbox("Select team" if lang=="en" else "اختر الفريق", all_t_dna, index=0, format_func=tn, key="dna_team")

    trait_id, trait_info = get_age_identity(sel_dna)
    if trait_id in AGE_TRAITS:
        emoji, en_t_txt, ar_t_txt, en_d_txt, ar_d_txt = AGE_TRAITS[trait_id]
        trait_title = ar_t_txt if lang == "ar" else en_t_txt
        trait_desc  = ar_d_txt if lang == "ar" else en_d_txt
        st.markdown(f"""
        <div class="identity-card">
          <div style="color:{MUTED};font-size:.7rem;text-transform:uppercase;letter-spacing:.1em">{"هوية الفريق" if lang=="ar" else "Squad Identity"}</div>
          <div class="identity-headline{ar_cls}">{emoji} {trait_title}</div>
          <div class="identity-sub">{trait_desc}</div>
          <div style="display:flex;gap:1.5rem;flex-wrap:wrap;margin-top:.8rem;font-size:.82rem">
            <div><span style="color:{MUTED}">{"متوسط العمر" if lang=="ar" else "Avg Age"}</span> <strong>{trait_info.get("avg_age","—")}</strong></div>
            <div><span style="color:{MUTED}">{"معدل الدوري" if lang=="ar" else "League Avg"}</span> <strong>{trait_info.get("league_avg_age","—")}</strong></div>
            <div><span style="color:{MUTED}">{"السعوديون" if lang=="ar" else "Saudi Players"}</span> <strong>{trait_info.get("pct_saudi","—")}%</strong></div>
            <div><span style="color:{MUTED}">{"عدد اللاعبين" if lang=="ar" else "Squad Size"}</span> <strong>{trait_info.get("squad_size","—")}</strong></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    dna_col1, dna_col2 = st.columns(2)

    # Age trend over 15 seasons
    with dna_col1:
        st.markdown(f'<div class="section-label">{"متوسط العمر عبر المواسم" if lang=="ar" else "Avg Age Across Seasons"}</div>', unsafe_allow_html=True)
        age_series = get_age_trend_series(sel_dna)
        if not age_series.empty:
            league_mean8 = snap["avg_age"].mean() if not snap.empty else 25.9
            fig_tr = dark_fig(f"{tn(sel_dna)} — Squad Age Trend", height=300)
            fig_tr.add_trace(go.Scatter(
                x=[s[:4] for s in age_series["season"]], y=age_series["avg_age"],
                mode="lines+markers", line=dict(color=BLUE, width=2.5), marker=dict(size=6),
                fill="tozeroy", fillcolor="rgba(124,108,240,0.12)",
                customdata=age_series[["squad_size","pct_saudi"]].values,
                hovertemplate="%{x}<br>Avg Age: %{y:.1f}<br>Squad: %{customdata[0]}<br>Saudi: %{customdata[1]:.0f}%<extra></extra>",
            ))
            fig_tr.add_hline(y=league_mean8, line=dict(color=MUTED, dash="dash", width=1), opacity=0.6,
                annotation_text="league avg", annotation_font_color=MUTED)
            fig_tr.update_layout(xaxis=dict(tickangle=-45), yaxis_title="Avg Age", showlegend=False)
            st.plotly_chart(fig_tr, use_container_width=True, config={"displayModeBar": False})

    # Squad turnover chart
    with dna_col2:
        st.markdown(f'<div class="section-label">{"دوران اللاعبين (% تغيير موسمي)" if lang=="ar" else "Squad Turnover (% Changed Season-to-Season)"}</div>', unsafe_allow_html=True)
        turnover = get_squad_turnover(sel_dna)
        if not turnover.empty:
            to_vals = turnover["turnover_pct"].fillna(0).tolist()
            to_clrs = [RED if v > 50 else GOLD if v > 30 else GREEN for v in to_vals]
            fig_to = dark_fig(f"{tn(sel_dna)} — Squad Turnover per Season", height=300)
            fig_to.add_trace(go.Bar(
                x=[s[:4] for s in turnover["season"]], y=to_vals,
                marker_color=to_clrs,
                text=[f"{v:.0f}%" for v in to_vals], textposition="outside",
                textfont=dict(color=WHITE, size=9),
                customdata=turnover[["retained","squad_size_prev"]].values,
                hovertemplate="%{x}<br>Turnover: %{y:.0f}%<br>Retained: %{customdata[0]} of %{customdata[1]}<extra></extra>",
            ))
            fig_to.add_hline(y=50, line=dict(color=MUTED, dash="dash", width=0.8), opacity=0.4,
                annotation_text="50%", annotation_font_color=MUTED)
            fig_to.update_layout(xaxis=dict(tickangle=-45), yaxis=dict(title="% Players Changed", range=[0,110]),
                showlegend=False)
            st.plotly_chart(fig_to, use_container_width=True, config={"displayModeBar": False})

    # Nationality breakdown
    st.markdown(f'<div class="section-label" style="margin-top:.5rem">{"جنسيات التشكيلة (الموسم الحالي)" if lang=="ar" else "Nationality Mix (Current Season)"}</div>', unsafe_allow_html=True)
    nat = get_nationality_breakdown(sel_dna)
    if nat:
        n1, n2, n3 = st.columns(3)
        n1.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{GREEN}">{nat["saudi_pct"]}%</div><div class="h2hlbl">{"لاعبون سعوديون" if lang=="ar" else "Saudi Players"}</div></div>', unsafe_allow_html=True)
        n2.markdown(f'<div class="h2hbox"><div class="h2hnum" style="color:{BLUE}">{nat["foreign_pct"]}%</div><div class="h2hlbl">{"لاعبون أجانب" if lang=="ar" else "Foreign Players"}</div></div>', unsafe_allow_html=True)
        n3.markdown(f'<div class="h2hbox"><div class="h2hnum">{nat["total_players"]}</div><div class="h2hlbl">{"إجمالي اللاعبين" if lang=="ar" else "Total Players"}</div></div>', unsafe_allow_html=True)

        if nat["top_foreign"]:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:.8rem;color:{MUTED}">{"أبرز الجنسيات الأجنبية:" if lang=="ar" else "Top foreign nations:"}</div>', unsafe_allow_html=True)
            flags = {"BRA":"🇧🇷","FRA":"🇫🇷","PRT":"🇵🇹","ESP":"🇪🇸","ARG":"🇦🇷","MAR":"🇲🇦","SEN":"🇸🇳",
                     "NLD":"🇳🇱","BEL":"🇧🇪","CMR":"🇨🇲","ALB":"🇦🇱","DZA":"🇩🇿","HRV":"🇭🇷","MLI":"🇲🇱",
                     "SRB":"🇷🇸","GRN":"🇬🇳","GHA":"🇬🇭","CIV":"🇨🇮","COD":"🇨🇩","TUN":"🇹🇳","EGY":"🇪🇬"}
            cols_nat = st.columns(min(5, len(nat["top_foreign"])))
            for i, (nation, count) in enumerate(nat["top_foreign"].items()):
                flag = flags.get(nation, "🌍")
                with cols_nat[i]:
                    st.markdown(f'<div style="text-align:center;font-size:1.5rem">{flag}</div><div style="text-align:center;font-size:.72rem;color:{MUTED}">{nation} ({count})</div>', unsafe_allow_html=True)

    github_box("gh_analytics")
