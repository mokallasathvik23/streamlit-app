import streamlit as st
import pandas as pd
import time as ts
import plotly.express as px
import numpy as np
import io

# --- Setup ---
st.set_page_config(
    page_title="Interactive Data Science Dashboard", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for improved UI
st.markdown("""
<style>
.stButton { margin-bottom: 0px !important; }
.stButton > button {
    background: transparent; border: none; padding: 8px 16px; text-align: left;
    color: #374151; font-weight: 500; width: 100%; border-radius: 8px;
    font-size: 14px; margin-bottom: 2px; transition: all 0.2s ease; color: white;
}
.stButton > button:hover { background-color: #f8fafc; color: #1e293b; }
.nav-active .stButton > button {
    background-color: #3b82f6 !important; color: white !important;
    border: 1px solid #2563eb !important;
}
.nav-active .stButton > button:hover {
    background-color: #2563eb !important; border: 1px solid #1d4ed8 !important;
}
.css-1d391kg { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"
if "df_original" not in st.session_state:
    st.session_state.df_original = None
if "df_cleaned" not in st.session_state:
    st.session_state.df_cleaned = None
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None
if "timer_running" not in st.session_state:
    st.session_state.timer_running = False
if "timer_paused" not in st.session_state:
    st.session_state.timer_paused = False
if "remaining_time" not in st.session_state:
    st.session_state.remaining_time = 0
if "total_time" not in st.session_state:
    st.session_state.total_time = 0

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("### Navigation")
    pages = ["🏠 Home", "🧼 Data Cleaning", "📊 Dashboard", "⏱ Timer", "💬 Chat"]
    for page in pages:
        if st.session_state.page == page:
            st.markdown('<div class="nav-active">', unsafe_allow_html=True)
        if st.button(page, key=page):
            st.session_state.page = page
            st.rerun()
        if st.session_state.page == page:
            st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Made by Sathvik Bobby")
# ----------------------------------
# ---------- HOME PAGE ------------
# ----------------------------------
if st.session_state.page == "🏠 Home":
    st.title("Project Dashboard")
    st.markdown("---")
    st.subheader("Welcome to our Interactive Data Science Dashboard!")
    st.write("Use the sidebar to navigate through different sections of our work.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("**🧼 Data Cleaning**\nSmart tools for cleaning your datasets")
    with col2:
        st.info("**📊 Dashboard**\nUpload and visualize any CSV data")
    with col3:
        st.info("**⏱ Timer**\nSet a countdown timer for your work sessions")
    with col4:
        st.info("**💬 Chat**\nInteract with our AI assistant")

    st.success("**✅ Ready to explore!**")

# ----------------------------------
# ---------- DATA CLEANING ---------
# ----------------------------------
elif st.session_state.page == "🧼 Data Cleaning":
    st.title("🧼 Smart Data Cleaning")
    st.subheader("Upload and clean your dataset")

    uploaded_file = st.file_uploader("Upload a CSV with missing values", type=["csv"], key="clean_uploader")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.df_original = df.copy()
        st.session_state.df_cleaned = df.copy()
        st.session_state.uploaded_filename = uploaded_file.name

    if st.session_state.df_original is None:
        st.info("Upload a CSV to start cleaning.")
        st.stop()

    df = st.session_state.df_cleaned
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    missing_mask = df.isnull()

    st.markdown("### 📄 Raw Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("### 🔍 Missing Value Analysis")
    if missing.empty:
        st.success("🎉 No missing values found!")
    else:
        missing_df = pd.DataFrame({
            "Column": missing.index,
            "Missing Count": missing.values,
            "Missing %": (missing.values / len(df) * 100).round(2),
            "Type": [df[col].dtype for col in missing.index]
        })
        st.dataframe(missing_df)

        method_selection = {}
        custom_values = {}

        st.markdown("### 🛠️ Imputation Method Selection")
        for col in missing_df["Column"]:
            dtype = df[col].dtype
            if pd.api.types.is_numeric_dtype(dtype):
                method = st.selectbox(
                    f"{col} (numeric)", 
                    ["Mean", "Median", "Mode", "Minimum", "Maximum", "Interpolate", 
                     "Forward Fill", "Backward Fill", "Custom Value", "Contextual"],
                    key=col
                )
                if method == "Custom Value":
                    val = st.text_input(f"Enter custom value for '{col}'", key=f"custom_{col}")
                    try:
                        custom_values[col] = float(val)
                    except:
                        custom_values[col] = np.nan
            else:
                method = st.selectbox(f"{col} (non-numeric)", ["Mode", "Custom Value", "Contextual"], key=col)
                if method == "Custom Value":
                    custom_values[col] = st.text_input(f"Enter custom value for '{col}'", key=f"custom_{col}")
            method_selection[col] = method

        def get_adjacent_values(df, row_idx, col_name, window_size=3):
            start = max(0, row_idx - window_size)
            end = min(len(df), row_idx + window_size + 1)
            return [df.iloc[i][col_name] for i in range(start, end) if i != row_idx and not pd.isna(df.iloc[i][col_name])]

        def contextual_imputation(df, col_name, window_size=3):
            series = df[col_name].copy()
            for idx in df[df[col_name].isna()].index:
                adjacent = get_adjacent_values(df, idx, col_name, window_size)
                if adjacent:
                    if pd.api.types.is_numeric_dtype(df[col_name]):
                        skew = pd.Series(adjacent).skew()
                        value = np.median(adjacent) if abs(skew) > 1 else np.mean(adjacent)
                    else:
                        mode = pd.Series(adjacent).mode()
                        value = mode.iloc[0] if not mode.empty else adjacent[0]
                else:
                    value = df[col_name].median() if pd.api.types.is_numeric_dtype(df[col_name]) else (
                        df[col_name].mode().iloc[0] if not df[col_name].mode().empty else "Unknown")
                series.at[idx] = value
            return series

        def impute_column(df, col_name, method):
            if method == "Mean":
                return df[col_name].fillna(df[col_name].mean())
            elif method == "Median":
                return df[col_name].fillna(df[col_name].median())
            elif method == "Mode":
                return df[col_name].fillna(df[col_name].mode().iloc[0] if not df[col_name].mode().empty else "Unknown")
            elif method == "Minimum":
                return df[col_name].fillna(df[col_name].min())
            elif method == "Maximum":
                return df[col_name].fillna(df[col_name].max())
            elif method == "Interpolate":
                return df[col_name].interpolate(method='linear', limit_direction='both')
            elif method == "Forward Fill":
                return df[col_name].fillna(method='ffill')
            elif method == "Backward Fill":
                return df[col_name].fillna(method='bfill')
            elif method == "Custom Value":
                return df[col_name].fillna(custom_values.get(col_name, np.nan))
            elif method == "Contextual":
                return contextual_imputation(df, col_name)
            else:
                return df[col_name]

        if st.button("🚀 Impute Missing Values"):
            for col, method in method_selection.items():
                df[col] = impute_column(df, col, method)
            st.session_state.df_cleaned = df.copy()
            st.success("✅ Missing values imputed successfully!")
            st.dataframe(df.head(), use_container_width=True)

    st.markdown("### 🧹 Additional Cleaning Tools")
    cleaning_tab1, cleaning_tab2, cleaning_tab3, cleaning_tab4 = st.tabs(["Rename Columns", "Drop Columns", "Convert Types", "Download"])
    
    with cleaning_tab1:
        st.markdown("##### ✏️ Rename Columns")
        col_to_rename = st.selectbox("Select column to rename", df.columns, key="rename_select")
        new_col_name = st.text_input("New name for the column", key="rename_input")
        if st.button("Rename Column", key="rename_btn"):
            if new_col_name:
                df.rename(columns={col_to_rename: new_col_name}, inplace=True)
                st.session_state.df_cleaned = df.copy()
                st.success(f"✅ Renamed '{col_to_rename}' to '{new_col_name}'.")
                st.rerun()
            else:
                st.warning("⚠️ Please enter a new column name.")

    with cleaning_tab2:
        st.markdown("##### 🗑️ Drop Columns")
        cols_to_drop = st.multiselect("Select columns to drop", df.columns, key="drop_select")
        if st.button("Drop Selected Columns", key="drop_btn"):
            if cols_to_drop:
                df.drop(columns=cols_to_drop, inplace=True)
                st.session_state.df_cleaned = df.copy()
                st.success("✅ Dropped selected columns.")
                st.rerun()
            else:
                st.warning("⚠️ Please select columns to drop.")

    with cleaning_tab3:
        st.markdown("##### 🔧 Convert Column Data Type")
        col_type_change = st.selectbox("Select column to change type", df.columns, key="type_select")
        new_type = st.selectbox("Convert to type", ["int", "float", "str", "category", "datetime"], key="type_convert")
        if st.button("Convert Type", key="convert_btn"):
            try:
                if new_type == "datetime":
                    df[col_type_change] = pd.to_datetime(df[col_type_change])
                else:
                    df[col_type_change] = df[col_type_change].astype(new_type)
                st.session_state.df_cleaned = df.copy()
                st.success(f"✅ Converted '{col_type_change}' to {new_type}.")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error converting type: {e}")

    with cleaning_tab4:
        st.markdown("##### 📥 Download Cleaned Data")
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Cleaned CSV",
            data=csv,
            file_name="cleaned_data.csv",
            mime="text/csv",
            key="download_btn"
        )

# ----------------------------------
# ---------- DASHBOARD ------------
# ----------------------------------
elif st.session_state.page == "📊 Dashboard":
    st.title("📊 Data Visualization Dashboard")
    
    # File uploader for dashboard
    uploaded_file = st.file_uploader("Upload new CSV (will replace existing data)", type=["csv"], key="dashboard_upload")
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.df_original = df.copy()
        st.session_state.df_cleaned = df.copy()
        st.session_state.uploaded_filename = uploaded_file.name
        st.success("✅ File uploaded successfully!")

    # Use cleaned data if available, otherwise original
    df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original

    if df is None:
        st.info("Please upload or clean a dataset first.")
        st.stop()

    st.markdown("### 📑 Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("### 📊 Dataset Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Shape:**", df.shape)
        st.write("**Memory Usage:**", f"{df.memory_usage().sum() / 1024:.1f} KB")
        st.write(f"**Columns:** {len(df.columns)}")
    with col2:
        st.write("**Data Types:**")
        st.write(df.dtypes.value_counts())

    st.markdown("### 📈 Interactive Visualizations")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    non_numeric_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    if len(numeric_cols) < 1:
        st.warning("No numeric columns available for plotting.")
    else:
        cols = st.selectbox("Number of Columns to Visualize", [1, 2, 3], key="viz_cols")
        
        if cols == 1:
            data = st.selectbox("Select Column", options=numeric_cols, key="viz_col_1")
            chart_type = st.selectbox("Select Chart Type", ["Histogram", "Pie", "Box", "Violin", "Density"])
            try:
                if chart_type == "Histogram":
                    fig = px.histogram(df, x=data, marginal='violin', nbins=30)
                elif chart_type == "Pie":
                    fig = px.pie(df, names=data if len(df[data].unique()) < 20 else df[data].value_counts().index[:20])
                elif chart_type == "Box":
                    fig = px.box(df, y=data)
                elif chart_type == "Violin":
                    fig = px.violin(df, y=data)
                elif chart_type == "Density":
                    fig = px.density_contour(df, x=data)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating chart: {str(e)}")

        elif cols == 2 and len(numeric_cols) >= 2:
            data1 = st.selectbox("X-axis", options=numeric_cols, key="viz_col2_1")
            data2 = st.selectbox("Y-axis", options=numeric_cols, key="viz_col2_2")
            color_col = st.selectbox("Color by", [None] + non_numeric_cols, key="viz_col2_color")
            chart_type = st.selectbox("Select Chart Type", ["Scatter", "Line", "Box", "Bar", "Polar", "Area"])
            try:
                if chart_type == "Scatter":
                    fig = px.scatter(df, x=data1, y=data2, color=color_col)
                elif chart_type == "Line":
                    fig = px.line(df, x=data1, y=data2, color=color_col)
                elif chart_type == "Box":
                    fig = px.box(df, x=data1, y=data2, color=color_col)
                elif chart_type == "Bar":
                    fig = px.bar(df, x=data1, y=data2, color=color_col)
                elif chart_type == "Polar":
                    fig = px.bar_polar(df, r=data2, theta=data1, color=color_col)
                elif chart_type == "Area":
                    fig = px.area(df, x=data1, y=data2, color=color_col)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating chart: {str(e)}")

        elif cols == 3 and len(numeric_cols) >= 3:
            data1 = st.selectbox("X-axis", options=numeric_cols, key="viz_col3_1")
            data2 = st.selectbox("Y-axis", options=numeric_cols, key="viz_col3_2")
            data3 = st.selectbox("Z-axis", options=numeric_cols, key="viz_col3_3")
            color_col = st.selectbox("Color by", [None] + non_numeric_cols, key="viz_col3_color")
            chart_type = st.selectbox("Select Chart Type", ["3D Scatter", "3D Line", "Density Heatmap"])
            try:
                if chart_type == "3D Scatter":
                    fig = px.scatter_3d(df, x=data1, y=data2, z=data3, color=color_col)
                elif chart_type == "3D Line":
                    fig = px.line_3d(df, x=data1, y=data2, z=data3, color=color_col)
                elif chart_type == "Density Heatmap":
                    fig = px.density_heatmap(df, x=data1, y=data2, z=data3, histfunc='avg')
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating chart: {str(e)}")

# ----------------------------------
# ---------- TIMER PAGE -----------
# ----------------------------------
elif st.session_state.page == "⏱ Timer":
    st.title("⏱ Interactive Countdown Timer")
    st.subheader("🕐 Set Timer Duration")
    
    input_method = st.radio("Choose input method:", ["Manual Entry", "Quick Presets"], horizontal=True)
    
    if input_method == "Manual Entry":
        col1, col2, col3 = st.columns(3)
        with col1:
            hours = st.number_input("Hours", min_value=0, max_value=23, value=0)
        with col2:
            minutes = st.number_input("Minutes", min_value=0, max_value=59, value=5)
        with col3:
            seconds = st.number_input("Seconds", min_value=0, max_value=59, value=0)
        total_seconds = hours * 3600 + minutes * 60 + seconds
    else:
        preset = st.selectbox("Select preset:", [
            "1 minute", "2 minutes", "5 minutes", "10 minutes", 
            "15 minutes", "25 minutes (Pomodoro)", "30 minutes", "1 hour"
        ])
        preset_map = {
            "1 minute": 60,
            "2 minutes": 120,
            "5 minutes": 300,
            "10 minutes": 600,
            "15 minutes": 900,
            "25 minutes (Pomodoro)": 1500,
            "30 minutes": 1800,
            "1 hour": 3600
        }
        total_seconds = preset_map[preset]
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        st.info(f"Selected: {hours:02d}:{minutes:02d}:{seconds:02d}")

    st.subheader("🎮 Timer Controls")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("▶️ Start", disabled=st.session_state.timer_running and not st.session_state.timer_paused):
            if total_seconds > 0:
                st.session_state.timer_running = True
                st.session_state.timer_paused = False
                st.session_state.remaining_time = total_seconds
                st.session_state.total_time = total_seconds
                st.rerun()
    with col2:
        if st.button("⏸️ Pause", disabled=not st.session_state.timer_running or st.session_state.timer_paused):
            st.session_state.timer_paused = True
            st.rerun()
    with col3:
        if st.button("▶️ Resume", disabled=not st.session_state.timer_paused):
            st.session_state.timer_paused = False
            st.rerun()
    with col4:
        if st.button("🛑 Stop"):
            st.session_state.timer_running = False
            st.session_state.timer_paused = False
            st.session_state.remaining_time = 0
            st.rerun()

    if st.session_state.timer_running:
        st.subheader("⏰ Timer Status")
        progress_placeholder = st.empty()
        time_placeholder = st.empty()
        status_placeholder = st.empty()
        
        if not st.session_state.timer_paused:
            while st.session_state.remaining_time > 0 and st.session_state.timer_running and not st.session_state.timer_paused:
                progress = 1 - (st.session_state.remaining_time / st.session_state.total_time)
                rem_hours = st.session_state.remaining_time // 3600
                rem_minutes = (st.session_state.remaining_time % 3600) // 60
                rem_seconds = st.session_state.remaining_time % 60
                
                if rem_hours > 0:
                    time_display = f"{int(rem_hours):02d}:{int(rem_minutes):02d}:{int(rem_seconds):02d}"
                else:
                    time_display = f"{int(rem_minutes):02d}:{int(rem_seconds):02d}"
                
                progress_placeholder.progress(progress)
                time_placeholder.markdown(f"### ⏱️ {time_display}")
                status_placeholder.info("Timer is running... Click 'Pause' to pause or 'Stop' to stop.")
                ts.sleep(1)
                st.session_state.remaining_time -= 1
            
            if st.session_state.remaining_time <= 0 and st.session_state.timer_running:
                progress_placeholder.progress(1.0)
                time_placeholder.markdown("### 🎉 00:00")
                status_placeholder.success("⏰ Timer completed!")
                st.balloons()
                st.session_state.timer_running = False
                st.session_state.timer_paused = False
        else:
            rem_hours = st.session_state.remaining_time // 3600
            rem_minutes = (st.session_state.remaining_time % 3600) // 60
            rem_seconds = st.session_state.remaining_time % 60
            
            if rem_hours > 0:
                time_display = f"{int(rem_hours):02d}:{int(rem_minutes):02d}:{int(rem_seconds):02d}"
            else:
                time_display = f"{int(rem_minutes):02d}:{int(rem_seconds):02d}"
            
            progress = 1 - (st.session_state.remaining_time / st.session_state.total_time)
            progress_placeholder.progress(progress)
            time_placeholder.markdown(f"### ⏸️ {time_display}")
            status_placeholder.warning("Timer is paused. Click 'Resume' to continue.")
    elif total_seconds > 0:
        st.subheader("⏰ Timer Ready")
        hours_display = total_seconds // 3600
        minutes_display = (total_seconds % 3600) // 60
        seconds_display = total_seconds % 60
        
        if hours_display > 0:
            time_display = f"{int(hours_display):02d}:{int(minutes_display):02d}:{int(seconds_display):02d}"
        else:
            time_display = f"{int(minutes_display):02d}:{int(seconds_display):02d}"
        
        st.markdown(f"### 🕐 {time_display}")
        st.info("Click 'Start' to begin the countdown!")
    else:
        st.warning("⚠️ Please set a valid timer duration.")

# ----------------------------------
# ---------- CHAT PAGE ------------
# ----------------------------------
elif st.session_state.page == "💬 Chat":
    st.title("💬 AI Chat Assistant")
    st.markdown(
        """
        <iframe class="chatbot-popup"
                src="https://www.chatbase.co/chatbot-iframe/AbakbSSL2ccqZllt_3WHO"
                allow="microphone;"
                frameborder="0"
                width="100%"
                height="500">
        </iframe>
        """,
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.info("This chatbot can help answer questions about data science, the dashboard features, or your uploaded data.")

# Simple footer
st.divider()
