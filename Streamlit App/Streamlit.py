"""
Created for "MINI-PROJECT: Reinforcement Learning - Multi-Armed Bandit(Week 28) Presentation
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
from matplotlib.patches import Patch

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="Multi-Armed Bandit RL Demo",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# THEME MANAGEMENT
# ============================================================================

def init_session_state():
    """Initialize session state variables"""
    if 'theme_applied' not in st.session_state:
        st.session_state.theme_applied = False
    if 'custom_css' not in st.session_state:
        st.session_state.custom_css = ""

def get_theme_css(theme_colors):
    """Generate custom CSS based on theme colors"""
    return f"""
    <style>
    /* Main container styling */
    .stApp {{
        background: linear-gradient(135deg, {theme_colors['bg_start']} 0%, {theme_colors['bg_end']} 100%);
    }}
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {theme_colors['sidebar_start']} 0%, {theme_colors['sidebar_end']} 100%);
        border-right: 2px solid {theme_colors['accent']};
    }}
    
    /* Headers */
    h1, h2, h3 {{
        color: {theme_colors['title']} !important;
        font-weight: bold !important;
    }}
    
    /* Main header special */
    .main-header {{
        font-size: 2.5rem;
        color: {theme_colors['title']};
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }}
    
    .sub-header {{
        font-size: 1.5rem;
        color: {theme_colors['subtitle']};
        margin-top: 1rem;
        border-left: 4px solid {theme_colors['accent']};
        padding-left: 1rem;
    }}
    
    /* Info boxes */
    .info-box {{
        background: linear-gradient(135deg, {theme_colors['box_start']} 0%, {theme_colors['box_end']} 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border: 1px solid {theme_colors['accent']};
        color: {theme_colors['text']};
    }}
    
    .success-box {{
        background: linear-gradient(135deg, {theme_colors['success_start']} 0%, {theme_colors['success_end']} 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid {theme_colors['accent_success']};
        color: {theme_colors['text']};
    }}
    
    /* Formula styling */
    .formula {{
        font-family: monospace;
        background-color: {theme_colors['code_bg']};
        color: {theme_colors['code_text']};
        padding: 0.5rem;
        border-radius: 0.5rem;
        text-align: center;
        font-size: 1.1rem;
    }}
    
    /* Metric cards */
    [data-testid="stMetricValue"] {{
        color: {theme_colors['metric_value']} !important;
        font-size: 1.8rem !important;
    }}
    
    [data-testid="stMetricLabel"] {{
        color: {theme_colors['metric_label']} !important;
    }}
    
    /* Button styling */
    .stButton > button {{
        background: linear-gradient(90deg, {theme_colors['button_start']} 0%, {theme_colors['button_end']} 100%);
        color: white !important;
        border: none;
        transition: transform 0.2s;
    }}
    
    .stButton > button:hover {{
        transform: scale(1.02);
        opacity: 0.95;
    }}
    
    /* Slider styling */
    .stSlider > div {{
        color: {theme_colors['accent']};
    }}
    
    /* Selectbox styling */
    .stSelectbox > div {{
        background-color: {theme_colors['select_bg']};
    }}
    
    /* Text color */
    .stMarkdown, p, li, label {{
        color: {theme_colors['text']};
    }}
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {{
        color: {theme_colors['text']};
    }}
    
    .stTabs [data-baseweb="tab-list"] {{
        gap: 2rem;
    }}
    
    /* Expander styling */
    .streamlit-expanderHeader {{
        color: {theme_colors['title']};
        background-color: {theme_colors['expander_bg']};
    }}
    
    /* Dataframe styling */
    .dataframe {{
        background-color: {theme_colors['table_bg']};
        color: {theme_colors['text']};
    }}
    
    /* Tree chart styling */
    .tree-container {{
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        border: 1px solid #ff6b6b;
        overflow-x: auto;
    }}
    .tree-title {{
        text-align: center;
        color: #ff6b6b;
        font-size: 1.3rem;
        font-weight: bold;
        margin-bottom: 15px;
        font-family: monospace;
    }}
    .tree-node {{
        text-align: center;
        padding: 10px;
        margin: 5px;
    }}
    .tree-level {{
        display: flex;
        justify-content: center;
        margin: 5px 0;
    }}
    .tree-box {{
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        border-radius: 8px;
        padding: 12px 20px;
        margin: 5px;
        border-left: 3px solid #ff6b6b;
        color: #f8f9fa;
        font-family: monospace;
        font-size: 0.85rem;
        min-width: 200px;
    }}
    .tree-arrow {{
        text-align: center;
        color: #ff6b6b;
        font-size: 1.2rem;
        margin: 5px 0;
    }}
    .formula-box {{
        background-color: #1e1e1e;
        border-radius: 6px;
        padding: 12px;
        margin: 10px 0;
        font-family: monospace;
        text-align: center;
        border: 1px solid #ff6b6b;
    }}
    .step-number {{
        color: #ff6b6b;
        font-weight: bold;
        font-size: 1rem;
    }}
    </style>
    """

def show_theme_settings():
    """Display theme configuration panel in sidebar (collapsible)"""
    with st.sidebar.expander("THEME SETTINGS", expanded=False):
        st.markdown("### Color Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            bg_start = st.color_picker("Background Start", "#667eea")
            bg_end = st.color_picker("Background End", "#764ba2")
            sidebar_start = st.color_picker("Sidebar Start", "#2c3e50")
            sidebar_end = st.color_picker("Sidebar End", "#3498db")
            title_color = st.color_picker("Title Color", "#ffffff")
        
        with col2:
            subtitle_color = st.color_picker("Subtitle Color", "#f0f0f0")
            accent_color = st.color_picker("Accent Color", "#ff6b6b")
            text_color = st.color_picker("Text Color", "#f8f9fa")
            metric_value = st.color_picker("Metric Value", "#00ff88")
            metric_label = st.color_picker("Metric Label", "#cccccc")
        
        st.markdown("### Box Colors")
        col3, col4 = st.columns(2)
        
        with col3:
            box_start = st.color_picker("Info Box Start", "#2d3748")
            box_end = st.color_picker("Info Box End", "#1a202c")
            success_start = st.color_picker("Success Box Start", "#22543d")
            success_end = st.color_picker("Success Box End", "#064e3b")
        
        with col4:
            code_bg = st.color_picker("Code Background", "#1e1e1e")
            code_text = st.color_picker("Code Text", "#d4d4d4")
            button_start = st.color_picker("Button Start", "#f093fb")
            button_end = st.color_picker("Button End", "#f5576c")
        
        theme_colors = {
            'bg_start': bg_start, 'bg_end': bg_end,
            'sidebar_start': sidebar_start, 'sidebar_end': sidebar_end,
            'title': title_color, 'subtitle': subtitle_color,
            'accent': accent_color, 'text': text_color,
            'metric_value': metric_value, 'metric_label': metric_label,
            'box_start': box_start, 'box_end': box_end,
            'success_start': success_start, 'success_end': success_end,
            'accent_success': '#22c55e',
            'code_bg': code_bg, 'code_text': code_text,
            'button_start': button_start, 'button_end': button_end,
            'select_bg': '#1e1e1e', 'expander_bg': '#2d3748',
            'table_bg': '#1e1e1e'
        }
        
        if st.button("Apply Theme", use_container_width=True):
            st.session_state.custom_css = get_theme_css(theme_colors)
            st.session_state.theme_applied = True
            st.rerun()
        
        if st.button("Reset to Default", use_container_width=True):
            default_colors = {
                'bg_start': '#667eea', 'bg_end': '#764ba2',
                'sidebar_start': '#2c3e50', 'sidebar_end': '#3498db',
                'title': '#ffffff', 'subtitle': '#f0f0f0',
                'accent': '#ff6b6b', 'text': '#f8f9fa',
                'metric_value': '#00ff88', 'metric_label': '#cccccc',
                'box_start': '#2d3748', 'box_end': '#1a202c',
                'success_start': '#22543d', 'success_end': '#064e3b',
                'code_bg': '#1e1e1e', 'code_text': '#d4d4d4',
                'button_start': '#f093fb', 'button_end': '#f5576c'
            }
            st.session_state.custom_css = get_theme_css(default_colors)
            st.session_state.theme_applied = True
            st.rerun()

# Initialize session state
init_session_state()

# Show theme settings (always in sidebar, collapsible)
show_theme_settings()

# Apply custom CSS if theme was applied
if st.session_state.custom_css:
    st.markdown(st.session_state.custom_css, unsafe_allow_html=True)

# ============================================================================
# BANDIT CLASSES
# ============================================================================

class Bandit:
    """Single slot machine with hidden win rate"""
    def __init__(self, true_win_rate, bandit_id):
        self.true_win_rate = true_win_rate
        self.bandit_id = bandit_id
        self.estimated_value = 0.5
        self.n_plays = 0
        
    def pull(self):
        if np.random.random() < self.true_win_rate:
            return 1
        return 0
    
    def update_estimate(self, reward, learning_rate):
        self.n_plays += 1
        self.estimated_value += learning_rate * (reward - self.estimated_value)


class EpsilonGreedyAgent:
    """Agent using epsilon-greedy strategy"""
    def __init__(self, n_bandits, epsilon, learning_rate):
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.n_bandits = n_bandits
        
    def choose_action(self, bandits):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_bandits)
        values = [b.estimated_value for b in bandits]
        return np.argmax(values)
    
    def learn(self, bandits, action, reward):
        bandits[action].update_estimate(reward, self.learning_rate)


def run_simulation(win_rates, n_steps, epsilon, learning_rate, progress_callback=None):
    """Run bandit simulation and return results"""
    bandits = [Bandit(rate, i) for i, rate in enumerate(win_rates)]
    agent = EpsilonGreedyAgent(len(bandits), epsilon, learning_rate)
    
    rewards_history = []
    actions_history = []
    estimates_history = [[] for _ in range(len(bandits))]
    
    for step in range(n_steps):
        action = agent.choose_action(bandits)
        reward = bandits[action].pull()
        agent.learn(bandits, action, reward)
        
        rewards_history.append(reward)
        actions_history.append(action)
        
        for i, b in enumerate(bandits):
            estimates_history[i].append(b.estimated_value)
        
        if progress_callback:
            progress_callback(step, n_steps)
    
    return {
        'bandits': bandits,
        'rewards': rewards_history,
        'actions': actions_history,
        'estimates': estimates_history,
        'total_reward': sum(rewards_history),
        'win_percentage': (sum(rewards_history) / n_steps) * 100
    }


# ============================================================================
# SIDEBAR - PARAMETERS
# ============================================================================

st.sidebar.markdown("# Game Configuration")
st.sidebar.markdown("---")

n_bandits = st.sidebar.slider("Number of Bandits", 2, 5, 3)

st.sidebar.markdown("### Win Rates")
win_rates = []
cols = st.sidebar.columns(n_bandits)
for i in range(n_bandits):
    rate = cols[i].slider(f"Bandit {chr(65+i)}", 0.0, 1.0, 0.3 + i*0.2, 0.05)
    win_rates.append(rate)

st.sidebar.markdown("---")
st.sidebar.markdown("### Algorithm Parameters")

epsilon = st.sidebar.slider(
    "Exploration Rate (epsilon)", 
    0.0, 1.0, 0.1, 0.01,
    help="Higher = more exploration, Lower = more exploitation"
)

learning_rate = st.sidebar.slider(
    "Learning Rate (alpha)", 
    0.01, 1.0, 0.1, 0.01,
    help="How quickly the agent updates its estimates"
)

n_steps = st.sidebar.select_slider(
    "Number of Plays",
    options=[500, 1000, 2000, 5000, 10000],
    value=2000
)

run_button = st.sidebar.button("RUN SIMULATION", type="primary", use_container_width=True)

# ============================================================================
# MAIN CONTENT
# ============================================================================

st.markdown('<div class="main-header">Multi-Armed Bandit</div>', unsafe_allow_html=True)
st.markdown('<div style="text-align: center; margin-bottom: 2rem;">Reinforcement Learning: Exploration(trying new machines to find the best one) vs Exploitation (sticking with the machine that seems best so far)</div>', unsafe_allow_html=True)

# ============================================================================
# THEORY SECTION WITH EPSILON-GREEDY TREE CHART
# ============================================================================

with st.expander("Theory: Understanding Reinforcement Learning", expanded=False):
    
    # EPSILON-GREEDY ALGORITHM TREE CHART
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">EPSILON-GREEDY ALGORITHM - </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Step 1: Initialization
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">STEP 1: INITIALIZATION</div>
        <div class="tree-level">
            <div class="tree-box">For each bandit i: Q[i] = 0.5 (initial estimate)</div>
            <div class="tree-box">n_plays[i] = 0 (play counter)</div>
        </div>
        <div class="tree-level">
            <div class="tree-box">Set exploration rate epsilon = 0.1 (10% explore, 90% exploit)</div>
            <div class="tree-box">Set learning rate alpha = 0.1 (how fast to learn)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="tree-arrow">▼</div>', unsafe_allow_html=True)
    
    # Step 2: Decision Making
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">STEP 2: DECISION MAKING (Choose which bandit to play)</div>
        <div class="tree-level">
            <div class="tree-box">Generate random number r in [0, 1)</div>
        </div>
        <div class="tree-level">
            <div class="tree-box"><span class="step-number">IF r < epsilon:</span><br>EXPLORE (10% of the time)<br>Action = random bandit</div>
            <div class="tree-box"><span class="step-number">ELSE (r >= epsilon):</span><br>EXPLOIT (90% of the time)<br>Action = argmax(Q[0], Q[1], ..., Q[n-1])<br>Play bandit with highest estimated value</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="tree-arrow">▼</div>', unsafe_allow_html=True)
    
    # Step 3: Environment Response
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">STEP 3: ENVIRONMENT RESPONSE (Play the chosen bandit)</div>
        <div class="tree-level">
            <div class="tree-box">Generate random number r in [0, 1)</div>
        </div>
        <div class="tree-level">
            <div class="tree-box"><span class="step-number">IF r < true_win_rate:</span><br>REWARD = 1 (WIN)</div>
            <div class="tree-box"><span class="step-number">ELSE (r >= true_win_rate):</span><br>REWARD = 0 (LOSE)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="tree-arrow">▼</div>', unsafe_allow_html=True)
    
    # Step 4: Learning Update
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">STEP 4: LEARNING (Update estimate for played bandit)</div>
        <div class="tree-level">
            <div class="tree-box">n_plays[action] = n_plays[action] + 1</div>
        </div>
        <div class="tree-level">
            <div class="tree-box">Compute Prediction Error = REWARD - Q[action]</div>
        </div>
        <div class="tree-level">
            <div class="tree-box">Update Estimate: Q[action] = Q[action] + alpha x (REWARD - Q[action])</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="tree-arrow">▼</div>', unsafe_allow_html=True)
    
    # Step 5: Repeat
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">STEP 5: REPEAT</div>
        <div class="tree-level">
            <div class="tree-box">Go back to STEP 2<br>Continue for total number of plays T</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="tree-arrow">▼</div>', unsafe_allow_html=True)
    
    # Final Output
    st.markdown("""
    <div class="tree-container">
        <div class="tree-title">FINAL OUTPUT</div>
        <div class="tree-level">
            <div class="tree-box">Final estimates Q[i] for each bandit (should be close to true win rates)</div>
            <div class="tree-box">Final play counts (best bandit played most often)</div>
            <div class="tree-box">Total wins achieved / Win percentage</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
        
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="formula-box">
        <strong>Reward Generation</strong><br>
        R = 1 with probability p (win)<br>
        R = 0 with probability 1-p (lose)<br>
        R ~ Bernoulli(p)
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="tree-container">
            <div class="tree-title">EXAMPLE CALCULATION</div>
            <div class="tree-level">
                <div class="tree-box">Before: Q = 0.5, alpha = 0.1<br>WIN (R = 1):<br>error = 1 - 0.5 = 0.5<br>Q_new = 0.5 + 0.1 x 0.5 = 0.55<br>(Estimate INCREASES after a win)</div>
                <div class="tree-box">Before: Q = 0.5, alpha = 0.1<br>LOSE (R = 0):<br>error = 0 - 0.5 = -0.5<br>Q_new = 0.5 + 0.1 x (-0.5) = 0.45<br>(Estimate DECREASES after a loss)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    
    with col3:
        st.markdown("""
        <div class="formula-box">
        <strong>Value Update</strong><br>
        Q_new(a) = Q_old(a) + alpha x (R - Q_old(a))<br>
        where alpha = learning rate
        </div>
        """, unsafe_allow_html=True)
    
       
    
    
   
# Best Bandit Info
best_idx = np.argmax(win_rates)
st.markdown(f"""
<div class="info-box">
Target Strategy: Always play Bandit {chr(65+best_idx)} (True win rate: {win_rates[best_idx]*100:.0f}%)
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SIMULATION EXECUTION
# ============================================================================

if run_button:
    progress_placeholder = st.empty()
    
    def update_progress(step, total):
        progress_placeholder.progress((step + 1) / total, text=f"Training agent... Step {step+1}/{total}")
    
    with st.spinner("Running simulation..."):
        results = run_simulation(win_rates, n_steps, epsilon, learning_rate, update_progress)
    
    progress_placeholder.empty()
    
    # Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Wins", f"{results['total_reward']:,}")
    with col2:
        st.metric("Win Percentage", f"{results['win_percentage']:.1f}%")
    with col3:
        st.metric("Optimal Win Rate", f"{max(win_rates)*100:.0f}%")
    with col4:
        st.metric("Gap to Optimal", f"{max(win_rates)*100 - results['win_percentage']:.1f}%")
    
    # Action Distribution
    st.markdown('<div class="sub-header">Which Bandits Were Played?</div>', unsafe_allow_html=True)
    
    action_counts = pd.Series(results['actions']).value_counts().sort_index()
    action_df = pd.DataFrame({
        'Bandit': [f"{chr(65+i)}" for i in range(len(win_rates))],
        'Times Played': action_counts.values if len(action_counts) == len(win_rates) else 
                       [action_counts.get(i, 0) for i in range(len(win_rates))],
        'True Win Rate': [f"{w*100:.0f}%" for w in win_rates],
        'Estimated Value': [f"{results['bandits'][i].estimated_value:.3f}" for i in range(len(win_rates))]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors_plot = ['#ff6b6b' if i == best_idx else '#4ecdc4' for i in range(len(win_rates))]
        bars = ax.bar(action_df['Bandit'], action_df['Times Played'], color=colors_plot, edgecolor='black')
        ax.set_xlabel('Bandit', fontsize=12)
        ax.set_ylabel('Times Played', fontsize=12)
        ax.set_title('Agent Play Distribution', fontsize=14)
        for bar, count in zip(bars, action_df['Times Played']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                   str(count), ha='center', va='bottom', fontsize=10)
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("### Detailed Statistics")
        st.dataframe(action_df, use_container_width=True)
    
    # Learning Progress
    st.markdown('<div class="sub-header">Learning Progress</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        window = min(100, n_steps // 20)
        rewards_smooth = pd.Series(results['rewards']).rolling(window=window).mean()
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(rewards_smooth, color='#2ecc71', linewidth=2, label=f'{window}-play average')
        ax.axhline(y=max(win_rates), color='red', linestyle='--', alpha=0.7, label='Optimal rate')
        ax.set_xlabel('Plays', fontsize=12)
        ax.set_ylabel('Win Rate', fontsize=12)
        ax.set_title('Agent Learning Over Time', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with col2:
        fig, ax = plt.subplots(figsize=(10, 5))
        for i in range(len(win_rates)):
            ax.plot(results['estimates'][i], label=f'Bandit {chr(65+i)} (True: {win_rates[i]*100:.0f}%)', linewidth=2)
        ax.axhline(y=max(win_rates), color='red', linestyle='--', alpha=0.7, label='Optimal')
        ax.set_xlabel('Plays', fontsize=12)
        ax.set_ylabel('Estimated Win Rate', fontsize=12)
        ax.set_title('Convergence of Estimates', fontsize=14)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    # Final Comparison
    st.markdown('<div class="sub-header">Final Results: True vs Estimated</div>', unsafe_allow_html=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(win_rates))
    width = 0.35
    
    true_bars = ax.bar(x - width/2, win_rates, width, label='True Win Rate', 
                        color='#3498db', alpha=0.7, edgecolor='black')
    est_bars = ax.bar(x + width/2, [b.estimated_value for b in results['bandits']], width, 
                       label="Agent's Estimate", color='#e74c3c', alpha=0.7, edgecolor='black')
    
    ax.set_xlabel('Bandit', fontsize=12)
    ax.set_ylabel('Win Rate', fontsize=12)
    ax.set_title('How Well Did the Agent Learn?', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Bandit {chr(65+i)}' for i in range(len(win_rates))])
    ax.legend()
    ax.set_ylim(0, 1)
    
    for bar in true_bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height*100:.0f}%', ha='center', va='bottom', fontsize=9)
    for bar in est_bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height*100:.0f}%', ha='center', va='bottom', fontsize=9)
    
    st.pyplot(fig)
    plt.close()
    
    # Performance Summary
    gap = max(win_rates)*100 - results['win_percentage']
    if gap < 10:
        st.markdown(f"""
        <div class="success-box">
        Excellent! The agent achieved {results['win_percentage']:.1f}% win rate, 
        only {gap:.1f}% below the optimal {max(win_rates)*100:.0f}%.
        </div>
        """, unsafe_allow_html=True)
    elif gap < 20:
        st.markdown(f"""
        <div class="success-box">
        Good! The agent learned effectively, achieving {results['win_percentage']:.1f}% 
        win rate. Try adjusting epsilon or increasing plays for better results.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="success-box">
        Learning in progress! The agent achieved {results['win_percentage']:.1f}% win rate. 
        Consider: Lower epsilon (less exploration) or more plays.
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("Click RUN SIMULATION in the sidebar to start training the agent.")
    
    # Example visualization
    st.markdown("### Example Output (Default Settings)")
    
    example_fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    np.random.seed(42)
    example_rewards = np.random.binomial(1, 0.3, 500)
    example_smooth = pd.Series(example_rewards).rolling(50).mean()
    ax1.plot(example_smooth, color='green')
    ax1.axhline(y=0.8, color='red', linestyle='--', label='Optimal (80%)')
    ax1.set_xlabel('Plays')
    ax1.set_ylabel('Win Rate')
    ax1.set_title('Learning Curve Example')
    ax1.legend()
    
    actions_example = [0, 0, 1, 2, 0, 2, 2, 2, 2, 2]
    action_counts_ex = pd.Series(actions_example).value_counts()
    ax2.bar(['A', 'B', 'C'], [action_counts_ex.get(0,0), action_counts_ex.get(1,0), action_counts_ex.get(2,0)], 
            color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
    ax2.set_xlabel('Bandit')
    ax2.set_ylabel('Times Played')
    ax2.set_title('Play Distribution Example')
    
    plt.tight_layout()
    st.pyplot(example_fig)
    plt.close()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
Mini-Project: Reinforcement Learning | Algorithm: Epsilon-Greedy | Based on Sutton & Barto
</div>
""", unsafe_allow_html=True)