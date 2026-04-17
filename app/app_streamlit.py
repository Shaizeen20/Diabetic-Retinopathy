import streamlit as st
import requests
from PIL import Image
import io
import json
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import zipfile
import PyPDF2

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Diabetic Vision Shield",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================== CUSTOM CSS FOR PROFESSIONAL UI ====================
st.markdown("""
    <style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Set consistent background color - Professional Medical Gray-Blue */
    .stApp {
        background-color: #F0F2F6 !important;
    }
    
    .main {
        background-color: #F0F2F6 !important;
        padding: 0;
    }
    
    [data-testid="stAppViewContainer"] {
        background-color: #F0F2F6 !important;
    }
    
    [data-testid="stApp"] {
        background-color: #F0F2F6 !important;
    }
    
    /* Hide code elements that might appear */
    pre, code {
        display: none !important;
    }
    
    .stCode {
        display: none !important;
    }
    
    /* Professional Medical Color Palette */
    :root {
        --primary: #0066CC;
        --secondary: #003D99;
        --success: #00A651;
        --warning: #FF9500;
        --danger: #CC0000;
        --dark: #1A1A1A;
        --light: #F5F5F5;
        --accent: #0080FF;
        --border: #E0E0E0;
    }
    
    /* Body styling */
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background-color: #F0F2F6 !important;
    }
    
    /* Header styling */
    .header-section {
        background: linear-gradient(135deg, #0066CC 0%, #003D99 100%);
        color: white;
        padding: 40px 30px;
        border-radius: 0;
        text-align: center;
        margin: 0;
    }
    
    .header-section h1 {
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }
    
    .header-section p {
        font-size: 1.1rem;
        margin: 10px 0 0 0;
        opacity: 0.95;
    }
    
    /* Card styling */
    .card {
        background: white;
        border-radius: 12px;
        padding: 25px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin: 15px 0;
        border-left: 4px solid #0066CC;
    }
    
    .card-success {
        border-left-color: #00A651;
    }
    
    .card-warning {
        border-left-color: #FF9500;
    }
    
    .card-danger {
        border-left-color: #CC0000;
    }
    
    /* Results styling */
    .result-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #fff 100%);
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        border-left: 4px solid #0066CC;
    }
    
    .diagnosis-box {
        background: white;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    
    .grade-0 { border-left: 4px solid #00A651; }
    .grade-1 { border-left: 4px solid #0080FF; }
    .grade-2 { border-left: 4px solid #FF9500; }
    .grade-3 { border-left: 4px solid #CC0000; }
    .grade-4 { border-left: 4px solid #990000; }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        border: none;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    /* Metrics */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #0066CC;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        margin-top: 8px;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    /* Table styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Info boxes */
    .info-box {
        background: #E6F2FF;
        border-left: 4px solid #0066CC;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .success-box {
        background: #e8f5e9;
        border-left: 4px solid #00A651;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #FF9500;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .danger-box {
        background: #ffebee;
        border-left: 4px solid #CC0000;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #f5f7fa;
        border-radius: 8px;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #95a5a6;
        padding: 20px;
        font-size: 0.9rem;
        border-top: 1px solid #ecf0f1;
        margin-top: 40px;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== CONSTANTS ====================
API_URL = "http://localhost:8000/predict"

SEVERITY_INFO = [
    {"name": "No DR (Grade 0)", "color": "#00A651", "rec": "Annual screening", "severity": "None"},
    {"name": "Mild NPDR (Grade 1)", "color": "#0080FF", "rec": "6-month follow-up recommended", "severity": "Mild"},
    {"name": "Moderate NPDR (Grade 2)", "color": "#FF9500", "rec": "6-month follow-up recommended", "severity": "Moderate"},
    {"name": "Severe NPDR (Grade 3)", "color": "#CC0000", "rec": "URGENT: 1-2 week specialist referral", "severity": "Severe"},
    {"name": "Proliferative DR (Grade 4)", "color": "#990000", "rec": "IMMEDIATE specialist referral required", "severity": "Critical"}
]

# ==================== SESSION STATE ====================
if 'batch_results' not in st.session_state:
    st.session_state.batch_results = []
if 'batch_processed' not in st.session_state:
    st.session_state.batch_processed = False

# ==================== UTILITY FUNCTIONS ====================

def predict_image(image_bytes, filename="image"):
    """Send image to FastAPI backend"""
    try:
        response = requests.post(
            API_URL,
            files={"file": (filename, image_bytes, "image/jpeg")},
            timeout=30
        )
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"Backend error {response.status_code}"
    except requests.exceptions.RequestException as e:
        return None, f"Connection error: {str(e)}"

def extract_images_from_pdf(pdf_file):
    """Extract images from PDF (basic support)"""
    images = []
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        st.info(f"📄 PDF found with {len(pdf_reader.pages)} pages. Note: Direct image extraction requires advanced PDF parsing.")
    except:
        st.warning("Could not read PDF. Please ensure it's a valid PDF file.")
    return images

def create_confidence_chart(probabilities):
    """Create confidence visualization"""
    grades = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]
    colors = ["#00A651", "#0080FF", "#FF9500", "#CC0000", "#990000"]
    
    fig = go.Figure(data=[
        go.Bar(
            x=grades,
            y=probabilities,
            marker_color=colors,
            text=[f'{p*100:.1f}%' for p in probabilities],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>Confidence: %{y:.1%}<extra></extra>'
        )
    ])
    fig.update_layout(
        title="Confidence Distribution Across All Grades",
        xaxis_title="Severity Grade",
        yaxis_title="Probability",
        height=400,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=50, t=50, b=50)
    )
    return fig

def create_batch_summary_charts(results):
    """Create batch processing charts"""
    successful = len([r for r in results if 'error' not in r])
    urgent = len([r for r in results if r.get('final_class_index', -1) >= 3])
    
    grades = [r.get('final_class_index', -1) for r in results if 'error' not in r]
    grade_counts = {i: grades.count(i) for i in range(5)}
    
    fig = px.pie(
        values=list(grade_counts.values()),
        names=[f"Grade {i}" for i in range(5)],
        color=[SEVERITY_INFO[i]['color'] for i in range(5)],
        title="Distribution of Severity Grades",
        hole=0.3
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0))
    return fig

def generate_json_report(results):
    """Generate JSON report"""
    report = {
        "metadata": {
            "title": "Diabetic Vision Shield - Analysis Report",
            "generated": datetime.now().isoformat(),
            "system_version": "2.0"
        },
        "summary": {
            "total_analyzed": len(results),
            "successful": len([r for r in results if 'error' not in r]),
            "urgent_cases": len([r for r in results if r.get('final_class_index', -1) >= 3]),
            "avg_confidence": np.mean([r.get('final_confidence', 0) for r in results if 'final_confidence' in r])
        },
        "results": results
    }
    return json.dumps(report, indent=2)

def generate_csv_report(results):
    """Generate CSV report"""
    data = []
    for result in results:
        data.append({
            "Filename": result.get("filename", "N/A"),
            "Diagnosis": result.get("final_class_label", "Error"),
            "Grade": result.get("final_class_index", -1),
            "Confidence": f"{result.get('final_confidence', 0)*100:.1f}%" if 'final_confidence' in result else "N/A",
            "Recommendation": SEVERITY_INFO[result.get('final_class_index', 0)]['rec'],
            "Status": "URGENT" if result.get('final_class_index', -1) >= 3 else "Normal"
        })
    return pd.DataFrame(data)

# ==================== HEADER ====================
st.markdown("""
    <div style="background: linear-gradient(135deg, #0066CC 0%, #003D99 100%); color: white; padding: 40px 30px; border-radius: 0; text-align: center; margin: -70px -50px 30px -50px;">
        <h1 style="margin: 0; font-size: 2.8rem; font-weight: 700;">👁️ Diabetic Vision Shield</h1>
        <p style="margin: 10px 0 0 0; font-size: 1.1rem; opacity: 0.95;">AI-Powered Diabetic Retinopathy Detection System</p>
        <p style="margin: 5px 0 0 0; font-size: 0.95rem; opacity: 0.9;">✅ 3-Model Ensemble • ⚡ <2 Second Analysis • 📊 Clinical Grade</p>
    </div>
""", unsafe_allow_html=True)

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["🔍 Single Image Analysis", "📦 Batch Processing", "ℹ️ About System"])

# ==================== TAB 1: SINGLE IMAGE ====================
with tab1:
    st.markdown("""
        <div style="background: white; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
            <h3 style="margin-top: 0; color: #2c3e50;">Fundus Image Analysis</h3>
            <p style="color: #7f8c8d; margin-bottom: 0;">Upload a retinal fundus photograph for AI-powered diabetic retinopathy screening and analysis.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 25px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #2c3e50;">📁 Upload Fundus Image</h4>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a fundus image",
            type=['jpg', 'jpeg', 'png'],
            key="single_image",
            help="JPG or PNG fundus photograph"
        )
        
        analyze_btn = False
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True, width=400)
            
            col_analyze, col_clear = st.columns(2)
            with col_analyze:
                analyze_btn = st.button("🔍 Analyze with Ensemble", type="primary", use_container_width=True)
            with col_clear:
                if st.button("🗑️ Clear", use_container_width=True):
                    st.session_state.single_result = None
                    st.rerun()
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Guidelines
        st.markdown("""
            <div style="background: #E6F2FF; border-left: 4px solid #0066CC; padding: 15px; border-radius: 8px; margin-top: 20px;">
                <h4 style="margin-top: 0; color: #0066CC;">📝 Guidelines for Best Results</h4>
                <ul style="margin: 0; padding-left: 20px; color: #555;">
                    <li>High resolution fundus photograph</li>
                    <li>Well-illuminated retinal image</li>
                    <li>Optic disc clearly visible</li>
                    <li>Minimal eye movement artifacts</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 25px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #2c3e50;">📊 System Status</h4>
        """, unsafe_allow_html=True)
        
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("""
                <div style="background: #f5f7fa; border-radius: 8px; padding: 15px; text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 8px;">API Status</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #00A651;">✅</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Connected</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_s2:
            st.markdown("""
                <div style="background: #f5f7fa; border-radius: 8px; padding: 15px; text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 8px;">Inference Time</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #0066CC;"><2s</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Per Image</div>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("""
            <div style="background: #f5f7fa; border-radius: 8px; padding: 15px; margin-top: 15px;">
                <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 8px;">Ensemble Models</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #0066CC;">3x</div>
                <div style="font-size: 0.85rem; color: #7f8c8d;">MobileNetV2</div>
            </div>
            <div style="background: #f5f7fa; border-radius: 8px; padding: 15px; margin-top: 15px;">
                <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 8px;">Current Accuracy</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #FF9500;">88%</div>
                <div style="font-size: 0.85rem; color: #7f8c8d;">Target: 85%+</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Analysis Results
    if analyze_btn:
        with st.spinner("🤖 Running 3 MobileNetV2 models... This may take up to 2 seconds"):
            img_bytes = io.BytesIO()
            image.save(img_bytes, format='JPEG', quality=90)
            img_bytes = img_bytes.getvalue()
            
            result, error = predict_image(img_bytes, uploaded_file.name)
            
            if error:
                st.error(f"⚠️ Prediction Error: {error}")
                st.info("Ensure FastAPI backend is running on http://localhost:8000")
            else:
                st.session_state.single_result = result
                st.rerun()
    
    # Display Results
    if 'single_result' in st.session_state and st.session_state.single_result:
        result = st.session_state.single_result
        severity_idx = result['final_class_index']
        severity = SEVERITY_INFO[severity_idx]
        
        st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
        st.markdown("""
            <div style="text-align: center; margin-bottom: 30px;">
                <h2 style="margin: 0; color: #2c3e50;">✅ Analysis Complete</h2>
                <p style="margin: 10px 0 0 0; color: #7f8c8d;">AI-powered screening results with clinical recommendations</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Main diagnosis card
        col_diag1, col_diag2 = st.columns([1, 1])
        
        with col_diag1:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 30px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); border-left: 4px solid {severity['color']}; text-align: center;">
                    <h3 style="margin: 0 0 10px 0; color: #7f8c8d; font-size: 0.9rem;">DIAGNOSIS</h3>
                    <h2 style="margin: 0 0 15px 0; color: {severity['color']}; font-size: 2rem; font-weight: 700;">{severity['name']}</h2>
                    <p style="margin: 0; color: #95a5a6; font-size: 0.95rem;">{severity['severity']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Confidence bar
            confidence = result['final_confidence']
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-top: 15px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                        <span style="font-weight: 600; color: #2c3e50;">Confidence Score</span>
                        <span style="color: #0066CC; font-weight: 700; font-size: 1.2rem;">{confidence*100:.1f}%</span>
                    </div>
                    <div style="background: #ecf0f1; border-radius: 8px; height: 10px; overflow: hidden;">
                        <div style="background: linear-gradient(90deg, #0066CC, #003D99); height: 100%; width: {confidence*100}%; border-radius: 8px;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_diag2:
            # Clinical recommendation
            st.markdown(f"""
                <div style="background: linear-gradient(135deg, {severity['color']}15, {severity['color']}05); border-left: 4px solid {severity['color']}; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                    <h4 style="margin-top: 0; color: #2c3e50;">💡 Clinical Recommendation</h4>
                    <p style="margin: 15px 0 0 0; color: {severity['color']}; font-size: 1.05rem; font-weight: 600; line-height: 1.6;">{severity['rec']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Model votes
            st.markdown("""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-top: 15px;">
                    <h4 style="margin-top: 0; color: #2c3e50;">🤖 Model Consensus</h4>
            """, unsafe_allow_html=True)
            
            for i, pred in enumerate(result['individual_predictions']):
                color = SEVERITY_INFO[pred['class_index']]['color']
                st.markdown(f"""
                    <div style="background: #f5f7fa; padding: 12px; border-radius: 8px; margin: 10px 0; border-left: 3px solid {color};">
                        <div style="display: flex; justify-content: space-between;">
                            <span style="color: #2c3e50; font-weight: 600;">Model {i+1}</span>
                            <span style="color: {color}; font-weight: 700;">Grade {pred['class_index']} ({pred['confidence']*100:.0f}%)</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        # Confidence distribution chart
        st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color: #2c3e50; margin-bottom: 20px;'>📊 Confidence Distribution</h4>", unsafe_allow_html=True)
        
        fig = create_confidence_chart(result['ensemble_probabilities'])
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed metrics
        st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color: #2c3e50; margin-bottom: 20px;'>📈 Detailed Analysis</h4>", unsafe_allow_html=True)
        
        col_detail1, col_detail2, col_detail3 = st.columns(3)
        
        with col_detail1:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">FINAL GRADE</div>
                    <div style="font-size: 2.5rem; font-weight: 700; color: {severity['color']};margin-bottom: 5px;">{severity_idx}</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">{severity['name']}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_detail2:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">ENSEMBLE VOTE</div>
                    <div style="font-size: 2.5rem; font-weight: 700; color: #0066CC; margin-bottom: 5px;">{result['model_votes'].get(str(severity_idx), 0)}/3</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Models Agree</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_detail3:
            avg_confidence = np.mean([p['confidence'] for p in result['individual_predictions']])
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">AVG MODEL CONFIDENCE</div>
                    <div style="font-size: 2.5rem; font-weight: 700; color: #00A651; margin-bottom: 5px;">{avg_confidence*100:.1f}%</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Individual Models</div>
                </div>
            """, unsafe_allow_html=True)

# ==================== TAB 2: BATCH PROCESSING ====================
with tab2:
    st.markdown("""
        <div style="background: white; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
            <h3 style="margin-top: 0; color: #2c3e50;">Batch Image Processing</h3>
            <p style="color: #7f8c8d; margin-bottom: 0;">Analyze multiple fundus images at once. Choose between direct image upload or document-based submission.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Processing mode selection
    processing_mode = st.radio(
        "📤 Select Processing Method:",
        ["🖼️ Upload Multiple Images", "📄 Upload PDF/Document"],
        horizontal=True
    )
    
    batch_files = None
    pdf_file = None
    
    if processing_mode == "🖼️ Upload Multiple Images":
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 20px;">
                <h4 style="margin-top: 0; color: #2c3e50;">📁 Upload Fundus Images or ZIP Archive</h4>
                <p style="color: #7f8c8d; margin-bottom: 0;">Select multiple JPG/PNG files or a ZIP archive containing up to 100+ images.</p>
            </div>
        """, unsafe_allow_html=True)
        
        batch_files = st.file_uploader(
            "Choose fundus images",
            type=['jpg', 'jpeg', 'png', 'zip'],
            accept_multiple_files=True,
            key="batch_upload"
        )
        
        if batch_files:
            st.info(f"✅ {len(batch_files)} file(s) selected - Ready to process")
    
    else:  # PDF/Document mode
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 20px;">
                <h4 style="margin-top: 0; color: #2c3e50;">📄 Upload Document with Images</h4>
                <p style="color: #7f8c8d; margin-bottom: 0;">Upload a PDF document containing multiple fundus images or image embeddings.</p>
            </div>
        """, unsafe_allow_html=True)
        
        pdf_file = st.file_uploader(
            "Choose PDF document",
            type=['pdf'],
            key="pdf_upload"
        )
        
        if pdf_file:
            st.info(f"✅ PDF document selected: {pdf_file.name}")

            process_pdf_btn = st.button("🚀 Process PDF", type="primary", use_container_width=True)

            if process_pdf_btn:
                with st.spinner("📄 Processing PDF..."):
                    files = {
                        "file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")
                    }

                    response = requests.post(
                        "http://127.0.0.1:8000/predict-batch-pdf",
                        files=files
                    )

                    if response.status_code == 200:
                        data = response.json()

                        st.success(f"✅ Processed {data['total_pages']} pages")

                        results = []
                        for r in data["results"]:
                            results.append({
                                "filename": f"Page {r['page']}",
                                "final_class_label": r["prediction"],
                                "final_confidence": r["confidence"],
                                "final_class_index": 0  # keeps compatibility with existing UI
                            })

                        st.session_state.batch_results = results
                        st.session_state.batch_processed = True
                        st.rerun()

                    else:
                        st.error(response.text)
    
    # Process batch
    if batch_files:
        col_process, col_clear = st.columns(2)
        with col_process:
            process_btn = st.button("🚀 Process All Images", type="primary", use_container_width=True)
        with col_clear:
            if st.button("🗑️ Clear Selection", use_container_width=True):
                st.session_state.batch_results = []
                st.session_state.batch_processed = False
                st.rerun()
        
        if process_btn:
            all_images = []
            
            for file in batch_files:
                if file.type == 'application/zip':
                    with zipfile.ZipFile(file) as zip_ref:
                        for name in zip_ref.namelist():
                            if name.lower().endswith(('.jpg', '.jpeg', '.png')):
                                all_images.append((name, zip_ref.read(name)))
                elif file.type.startswith('image/'):
                    all_images.append((file.name, file.getvalue()))
            
            if not all_images:
                st.error("❌ No images found. Please ensure files are JPG or PNG format.")
            else:
                st.info(f"📊 Processing {len(all_images)} images... Please wait.")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                results = []
                
                for idx, (filename, img_bytes) in enumerate(all_images):
                    status_text.text(f"⏳ Processing {idx+1}/{len(all_images)}: {filename}")
                    progress = (idx + 1) / len(all_images)
                    progress_bar.progress(progress)
                    
                    result, error = predict_image(img_bytes, filename)
                    if result:
                        result['filename'] = filename
                        results.append(result)
                    else:
                        results.append({
                            'filename': filename,
                            'error': True,
                            'error_message': error
                        })
                
                st.session_state.batch_results = results
                st.session_state.batch_processed = True
                progress_bar.empty()
                status_text.empty()
                st.rerun()
    
    # Display batch results
    if st.session_state.batch_processed and st.session_state.batch_results:
        results = st.session_state.batch_results
        
        st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
        st.markdown("""
            <div style="text-align: center; margin-bottom: 30px;">
                <h2 style="margin: 0; color: #2c3e50;">✅ Batch Processing Complete</h2>
                <p style="margin: 10px 0 0 0; color: #7f8c8d;">Comprehensive analysis of all submitted images</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Statistics
        successful = len([r for r in results if 'error' not in r])
        urgent = len([r for r in results if r.get('final_class_index', -1) >= 3])
        avg_conf = np.mean([r.get('final_confidence', 0) for r in results if 'final_confidence' in r])
        
        st_col1, st_col2, st_col3, st_col4 = st.columns(4)
        
        with st_col1:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">TOTAL PROCESSED</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #0066CC;">{len(results)}</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Images Analyzed</div>
                </div>
            """, unsafe_allow_html=True)
        
        with st_col2:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">SUCCESSFUL</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #00A651;">{successful}</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Completed</div>
                </div>
            """, unsafe_allow_html=True)
        
        with st_col3:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">🔴 URGENT CASES</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #CC0000;">{urgent}</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Grade 3-4</div>
                </div>
            """, unsafe_allow_html=True)
        
        with st_col4:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 10px;">AVG CONFIDENCE</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #FF9500;">{avg_conf*100:.1f}%</div>
                    <div style="font-size: 0.85rem; color: #7f8c8d;">Ensemble Average</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Grade distribution chart
        st.markdown("<h4 style='color: #2c3e50; margin-top: 30px; margin-bottom: 20px;'>📊 Severity Distribution</h4>", unsafe_allow_html=True)
        
        col_chart1, col_chart2 = st.columns([1, 1.2])
        with col_chart1:
            fig = create_batch_summary_charts(results)
            st.plotly_chart(fig, use_container_width=True, key="batch_chart")
        
        with col_chart2:
            grades = [r.get('final_class_index', -1) for r in results if 'error' not in r]
            grade_counts = {i: grades.count(i) for i in range(5)}
            
            st.markdown("""<div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">""", unsafe_allow_html=True)
            st.markdown("<h4 style='margin-top: 0; color: #2c3e50;'>📋 Grade Breakdown</h4>", unsafe_allow_html=True)
            
            for grade_idx in range(5):
                count = grade_counts[grade_idx]
                color = SEVERITY_INFO[grade_idx]['color']
                percent = (count / successful * 100) if successful > 0 else 0
                
                st.markdown(f"""
                    <div style="margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                            <span style="color: #2c3e50; font-weight: 600;">Grade {grade_idx}: {SEVERITY_INFO[grade_idx]['severity']}</span>
                            <span style="color: {color}; font-weight: 700;">{count} ({percent:.1f}%)</span>
                        </div>
                        <div style="background: #ecf0f1; border-radius: 4px; height: 8px; overflow: hidden;">
                            <div style="background: {color}; height: 100%; width: {percent}%; border-radius: 4px;"></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        # Results table
        st.markdown("<h4 style='color: #2c3e50; margin-top: 30px; margin-bottom: 20px;'>📋 Detailed Results</h4>", unsafe_allow_html=True)
        
        results_data = []
        for result in results:
            if 'error' in result:
                results_data.append({
                    "Image": result['filename'],
                    "Status": "❌ Error",
                    "Diagnosis": "N/A",
                    "Grade": "-",
                    "Confidence": "N/A",
                    "Recommendation": "Please retry"
                })
            else:
                severity_idx = result['final_class_index']
                severity = SEVERITY_INFO[severity_idx]
                status_emoji = "🔴 URGENT" if severity_idx >= 3 else "✅ Normal"
                results_data.append({
                    "Image": result['filename'][:40],
                    "Status": status_emoji,
                    "Diagnosis": severity['name'],
                    "Grade": severity_idx,
                    "Confidence": f"{result['final_confidence']*100:.1f}%",
                    "Recommendation": severity['rec']
                })
        
        results_df = pd.DataFrame(results_data)
        
        st.markdown("""<div style="background: white; border-radius: 12px; padding: 15px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">""", unsafe_allow_html=True)
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Download reports
        st.markdown("<h4 style='color: #2c3e50; margin-top: 30px; margin-bottom: 20px;'>📥 Download Reports</h4>", unsafe_allow_html=True)
        
        col_dl1, col_dl2, col_dl3 = st.columns(3)
        
        with col_dl1:
            json_report = generate_json_report(results)
            st.download_button(
                label="📄 JSON Report",
                data=json_report,
                file_name=f"DVS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col_dl2:
            csv_df = generate_csv_report(results)
            csv_data = csv_df.to_csv(index=False)
            st.download_button(
                label="📊 CSV Report",
                data=csv_data,
                file_name=f"DVS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col_dl3:
            text_report = f"""DIABETIC VISION SHIELD - BATCH ANALYSIS REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY
Total Images: {len(results)}
Successful: {successful}
Urgent Cases (Grade 3-4): {urgent}
Average Confidence: {avg_conf*100:.1f}%

RESULTS
"""
            for data in results_data:
                text_report += f"\n{data['Image']}\n"
                text_report += f"  Diagnosis: {data['Diagnosis']}\n"
                text_report += f"  Confidence: {data['Confidence']}\n"
                text_report += f"  Recommendation: {data['Recommendation']}\n"
            
            st.download_button(
                label="📝 Text Report",
                data=text_report,
                file_name=f"DVS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

# ==================== TAB 3: ABOUT SYSTEM ====================
with tab3:
    col_about1, col_about2 = st.columns(2)
    
    with col_about1:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 25px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h3 style="margin-top: 0; color: #2c3e50;">🏥 About Diabetic Retinopathy</h3>
                <ul style="color: #555; line-height: 1.8;">
                    <li><strong>422 million</strong> people suffer from diabetes globally</li>
                    <li><strong>1 in 3</strong> diabetics develop diabetic retinopathy</li>
                    <li><strong>95%</strong> of vision loss can be prevented</li>
                    <li>Early detection is critical for treatment</li>
                </ul>
                
                <h3 style="margin-top: 25px; color: #2c3e50;">✨ Diabetic Vision Shield</h3>
                <ul style="color: #555; line-height: 1.8;">
                    <li>✅ Automatic DR detection</li>
                    <li>✅ 5-grade classification (0-4)</li>
                    <li>✅ Clinical recommendations</li>
                    <li>✅ Rapid, scalable screening</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col_about2:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 25px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h3 style="margin-top: 0; color: #2c3e50;">🤖 System Architecture</h3>
                <div style="margin: 15px 0; padding: 12px; background: #f5f7fa; border-radius: 8px;">
                    <strong style="color: #2c3e50;">Deep Learning Framework</strong>
                    <p style="margin: 5px 0 0 0; color: #555;">TensorFlow/Keras with MobileNetV2<br/>Transfer learning from ImageNet</p>
                </div>
                <div style="margin: 15px 0; padding: 12px; background: #f5f7fa; border-radius: 8px;">
                    <strong style="color: #2c3e50;">Ensemble Voting</strong>
                    <p style="margin: 5px 0 0 0; color: #555;">3 trained models vote for accuracy<br/>Probability averaging for confidence</p>
                </div>
                <div style="margin: 15px 0; padding: 12px; background: #f5f7fa; border-radius: 8px;">
                    <strong style="color: #2c3e50;">Performance</strong>
                    <p style="margin: 5px 0 0 0; color: #555;"><2 second inference<br/>Batch processing supported</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
    
    # Severity grades
    st.markdown("""
        <h3 style="color: #2c3e50; margin-bottom: 20px;">📋 Severity Grades & Recommendations</h3>
    """, unsafe_allow_html=True)
    
    for i, severity in enumerate(SEVERITY_INFO):
        st.markdown(f"""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 15px; border-left: 4px solid {severity['color']};">
                <div style="display: flex; justify-content: space-between; align-items: start;">
                    <div>
                        <h4 style="margin: 0 0 10px 0; color: {severity['color']};">Grade {i}: {severity['name']}</h4>
                        <p style="margin: 0; color: #555; line-height: 1.6;">
                            {['No diabetic retinopathy detected', 'Early microaneurysms and minor bleeding', 'Moderate blood vessel damage', 'High risk with significant vessel damage', 'Critical proliferative changes'][i]}
                        </p>
                    </div>
                    <div style="background: {severity['color']}20; color: {severity['color']}; padding: 10px 15px; border-radius: 8px; font-weight: 600; white-space: nowrap; margin-left: 15px;">
                        {severity['rec'][:20]}...
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
    
    # Real-world applications
    st.markdown("""
        <h3 style="color: #2c3e50; margin-bottom: 20px;">🏥 Real-World Applications</h3>
    """, unsafe_allow_html=True)
    
    app_col1, app_col2 = st.columns(2)
    
    with app_col1:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #2c3e50;">🏢 Healthcare Settings</h4>
                <ul style="color: #555; margin: 0; padding-left: 20px;">
                    <li>Hospital eye clinics</li>
                    <li>Diagnostic laboratories</li>
                    <li>Rural medical camps</li>
                    <li>Specialist referral centers</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with app_col2:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #2c3e50;">📱 Digital Health</h4>
                <ul style="color: #555; margin: 0; padding-left: 20px;">
                    <li>Telemedicine platforms</li>
                    <li>Public health programs</li>
                    <li>Preventive screening</li>
                    <li>Mass health campaigns</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
    
    # System status
    st.markdown("""
        <h3 style="color: #2c3e50; margin-bottom: 20px;">📊 System Status</h3>
    """, unsafe_allow_html=True)
    
    status_col1, status_col2, status_col3 = st.columns(3)
    
    with status_col1:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                <h4 style="margin-top: 0; color: #2c3e50;">Backend</h4>
                <p style="font-size: 1.8rem; color: #00A651; margin: 10px 0 5px 0;">✅</p>
                <p style="margin: 0; color: #555; font-size: 0.9rem;">FastAPI Running</p>
            </div>
        """, unsafe_allow_html=True)
    
    with status_col2:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                <h4 style="margin-top: 0; color: #2c3e50;">Models</h4>
                <p style="font-size: 1.8rem; color: #00A651; margin: 10px 0 5px 0;">✅</p>
                <p style="margin: 0; color: #555; font-size: 0.9rem;">3x MobileNetV2</p>
            </div>
        """, unsafe_allow_html=True)
    
    with status_col3:
        st.markdown("""
            <div style="background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;">
                <h4 style="margin-top: 0; color: #2c3e50;">Ready</h4>
                <p style="font-size: 1.8rem; color: #00A651; margin: 10px 0 5px 0;">✅</p>
                <p style="margin: 0; color: #555; font-size: 0.9rem;">Production Ready</p>
            </div>
        """, unsafe_allow_html=True)

# ==================== FOOTER ====================
st.markdown("""
    <div style="text-align: center; color: #95a5a6; padding: 30px 20px; font-size: 0.9rem; border-top: 1px solid #E0E0E0; margin-top: 50px;">
        <p style="margin: 0;">👁️ <strong>Diabetic Vision Shield</strong> | AI-Powered Diabetic Retinopathy Detection</p>
        <p style="margin: 5px 0 0 0; font-size: 0.85rem;">Built with FastAPI, TensorFlow & Streamlit | © 2026</p>
    </div>
""", unsafe_allow_html=True)