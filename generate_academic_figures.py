"""
Academic Figure Generator for University Thesis:
"GESTURE-BASED SCREEN NAVIGATION USING MACHINE LEARNING"
Chapter 4 – Results and Discussion

Generates publication-quality 300 DPI PNG and scalable vector SVG figures:
1. Figure 4.1: Master Pipeline Architecture (Complete 16:9 Landscape)
2. Figure 4.2: Step 1 - Real-Time Visual Data Acquisition & Gesture Input
3. Figure 4.3: Step 2 - MediaPipe Hands 21 3D Landmark Skeletal Extraction
4. Figure 4.4: Step 3 - Feature Processing & Translation-Invariant Coordinate Normalization
5. Figure 4.5: Step 4 - Dynamic Gesture Temporal Sliding Window & Swipe Detection
6. Figure 4.6: Step 5 - Random Forest Ensemble Architecture & Majority Voting
7. Figure 4.7: Step 6 - Output Navigation Command Mapping & OS Event Injection
8. Figure 4.8: Step 7 - Performance Evaluation Metrics Framework & Discussion
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
import matplotlib.patheffects as patheffects

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(WORKSPACE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Optionally copy external render assets if BRAIN_DIR env var is set
BRAIN_DIR = os.environ.get("BRAIN_DIR", "")
if BRAIN_DIR and os.path.exists(BRAIN_DIR):
    for fname in os.listdir(BRAIN_DIR):
        if fname.endswith(".jpg") or fname.endswith(".png"):
            src = os.path.join(BRAIN_DIR, fname)
            if any(k in fname for k in ["gesture_pipeline", "step1", "step2"]):
                dst = os.path.join(OUTPUT_DIR, f"ai_render_{fname}")
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    pass

# Styling Palette (IEEE / Academic Technical Blueprint Style)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

C_BG = '#FFFFFF'
C_PANEL = '#F8FAFC'
C_ACCENT = '#EFF6FF'
C_BORDER = '#1E293B'
C_MUTED_BORDER = '#94A3B8'
C_DARK = '#0F172A'
C_MUTED = '#475569'
C_BLUE = '#1D4ED8'
C_TEAL = '#0369A1'
C_GREEN = '#15803D'
C_AMBER = '#B45309'
C_RED = '#B91C1C'

# Helper: Draw rounded technical card
def draw_card(ax, x, y, w, h, title="", subtitle="", bg=C_PANEL, border=C_BORDER, lw=1.2, radius=0.012):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                           fc=bg, ec=border, lw=lw, zorder=2)
    ax.add_patch(patch)
    if title:
        # Header banner
        header_h = min(0.045, h * 0.16)
        hpatch = FancyBboxPatch((x, y + h - header_h), w, header_h,
                                boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc='#E2E8F0', ec=border, lw=lw, zorder=3)
        ax.add_patch(hpatch)
        # Cover bottom curves of header
        rect = Rectangle((x, y + h - header_h), w, header_h * 0.5, fc='#E2E8F0', ec='#E2E8F0', zorder=3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha='center', va='center',
                fontsize=8.5, weight='bold', color=C_DARK, zorder=4)
    if subtitle:
        ax.text(x + w / 2, y + h - 0.06, subtitle, ha='center', va='center',
                fontsize=7.5, style='italic', color=C_MUTED, zorder=4)

# Helper: Draw technical arrow
def draw_arrow(ax, x1, y1, x2, y2, label="", color=C_BLUE, lw=1.5, ls='-'):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                            mutation_scale=14, color=color, lw=lw, linestyle=ls, zorder=5)
    ax.add_patch(arrow)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.015, label, ha='center', va='bottom',
                fontsize=7.5, weight='bold', color=color, zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='#FFFFFF', ec='none', alpha=0.85))

# Helper: Hand landmark skeleton model
HAND_COORDS = {
    0: (0.0, 0.0),          # Wrist
    1: (-0.32, 0.22),       # CMC
    2: (-0.52, 0.45),       # MCP
    3: (-0.65, 0.65),       # IP
    4: (-0.72, 0.85),       # TIP
    5: (-0.26, 0.65),       # Index MCP
    6: (-0.30, 0.98),       # PIP
    7: (-0.32, 1.22),       # DIP
    8: (-0.33, 1.42),       # TIP
    9: (-0.02, 0.70),       # Middle MCP
    10: (-0.02, 1.08),      # PIP
    11: (-0.02, 1.35),      # DIP
    12: (-0.02, 1.58),      # TIP
    13: (0.22, 0.65),       # Ring MCP
    14: (0.24, 0.98),       # PIP
    15: (0.25, 1.23),       # DIP
    16: (0.26, 1.44),       # TIP
    17: (0.45, 0.55),       # Pinky MCP
    18: (0.50, 0.82),       # PIP
    19: (0.53, 1.02),       # DIP
    20: (0.55, 1.22)        # TIP
}

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

def draw_hand_landmarks(ax, cx, cy, scale=0.08, show_numbers=True, wrist_color='#DC2626'):
    pts = {i: (cx + x * scale, cy + y * scale) for i, (x, y) in HAND_COORDS.items()}
    # Bones
    for p1, p2 in HAND_BONES:
        ax.plot([pts[p1][0], pts[p2][0]], [pts[p1][1], pts[p2][1]],
                color='#2563EB', lw=1.8, zorder=3, alpha=0.9)
    # Joints
    for i, (x, y) in pts.items():
        if i == 0:
            c = Circle((x, y), 0.009, fc=wrist_color, ec='#7F1D1D', lw=1.2, zorder=5)
        else:
            c = Circle((x, y), 0.006, fc='#FFFFFF', ec='#1E3A8A', lw=1.0, zorder=4)
        ax.add_patch(c)
        if show_numbers:
            ax.text(x + 0.008, y, str(i), fontsize=6, weight='bold', color=C_DARK, zorder=6, va='center')
    return pts

def draw_simplified_tree(ax, root_x, root_y, w, h, tree_id=1):
    """Draws a clean decision tree structure."""
    # Levels: Root (1), L1 (2), L2 (4)
    r = (root_x, root_y)
    l1_left = (root_x - w * 0.35, root_y - h * 0.45)
    l1_right = (root_x + w * 0.35, root_y - h * 0.45)
    
    l2_1 = (l1_left[0] - w * 0.20, l1_left[1] - h * 0.45)
    l2_2 = (l1_left[0] + w * 0.20, l1_left[1] - h * 0.45)
    l2_3 = (l1_right[0] - w * 0.20, l1_right[1] - h * 0.45)
    l2_4 = (l1_right[0] + w * 0.20, l1_right[1] - h * 0.45)
    
    # Branches
    lines = [(r, l1_left), (r, l1_right),
             (l1_left, l2_1), (l1_left, l2_2),
             (l1_right, l2_3), (l1_right, l2_4)]
    for (x1, y1), (x2, y2) in lines:
        ax.plot([x1, x2], [y1, y2], color='#64748B', lw=1.0, zorder=3)
        
    # Nodes
    internal_nodes = [r, l1_left, l1_right]
    for x, y in internal_nodes:
        node = Circle((x, y), 0.008, fc='#DBEAFE', ec='#1D4ED8', lw=1.0, zorder=4)
        ax.add_patch(node)
        
    leaf_nodes = [l2_1, l2_2, l2_3, l2_4]
    for x, y in leaf_nodes:
        leaf = Rectangle((x - 0.007, y - 0.007), 0.014, 0.014, fc='#DCFCE7', ec='#15803D', lw=1.0, zorder=4)
        ax.add_patch(leaf)
        
    ax.text(root_x, root_y + 0.018, f"$T_{{{tree_id}}}$", ha='center', va='bottom',
            fontsize=7, weight='bold', color=C_DARK, zorder=5)

# ==============================================================================
# FIGURE 4.1: MASTER PIPELINE ARCHITECTURE (16:9 LANDSCAPE)
# ==============================================================================
def generate_figure_4_1():
    print("Generating Figure 4.1: Master Pipeline Architecture...")
    fig = plt.figure(figsize=(19.2, 10.8), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Header
    ax.text(0.5, 0.965, "RESULTS AND DISCUSSION – REAL-TIME GESTURE-BASED SCREEN NAVIGATION",
            ha='center', va='top', fontsize=16, weight='bold', color=C_DARK)
    ax.text(0.5, 0.938, "End-to-End System Architecture: Input Acquisition → MediaPipe Perception → Normalization → Random Forest ML → OS Navigation",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.text(0.025, 0.968, "CHAPTER 4: RESULTS & DISCUSSION", ha='left', va='top', fontsize=8.5, weight='bold', color='#64748B')
    ax.text(0.975, 0.968, "FIG. 4.1: SYSTEM PIPELINE SPECIFICATION", ha='right', va='top', fontsize=8.5, weight='bold', color='#64748B')
    ax.plot([0.025, 0.975], [0.922, 0.922], color=C_MUTED_BORDER, lw=1.2)
    
    # -------------------------------------------------------------------------
    # SECTION 1: INPUT – REAL-TIME VISUAL DATA (Left Column)
    # -------------------------------------------------------------------------
    col1_x, col1_w = 0.025, 0.285
    col1_y, col1_h = 0.310, 0.595
    draw_card(ax, col1_x, col1_y, col1_w, col1_h,
              title="INPUT – REAL-TIME VISUAL DATA",
              subtitle="Optical Sensing & Pose Initialization",
              bg='#FAFAFA', border=C_BORDER)
              
    # Sub-card: Laptop & Webcam Hardware Rig
    hw_x, hw_y, hw_w, hw_h = col1_x + 0.015, col1_y + 0.320, col1_w - 0.030, 0.205
    draw_card(ax, hw_x, hw_y, hw_w, hw_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(hw_x + 0.01, hw_y + hw_h - 0.015, "Hardware Setup: Laptop & Optical Sensor",
            fontsize=8, weight='bold', color=C_DARK)
            
    # Draw Laptop Sketch
    lx, ly, lw, lh = hw_x + 0.02, hw_y + 0.02, 0.10, 0.13
    # Screen
    ax.add_patch(FancyBboxPatch((lx, ly + 0.04), lw, lh * 0.70, boxstyle="round,pad=0,rounding_size=0.005",
                               fc='#F1F5F9', ec=C_BORDER, lw=1.2))
    ax.add_patch(Rectangle((lx + 0.006, ly + 0.048), lw - 0.012, lh * 0.58,
                           fc='#FFFFFF', ec=C_MUTED_BORDER, lw=0.8))
    # Webcam module
    ax.add_patch(FancyBboxPatch((lx + lw*0.35, ly + 0.04 + lh*0.70 - 0.006), lw*0.30, 0.012,
                               boxstyle="round,pad=0,rounding_size=0.003", fc='#0F172A', ec=C_BORDER, lw=0.9))
    ax.add_patch(Circle((lx + lw*0.5, ly + 0.04 + lh*0.70), 0.0035, fc='#0284C7', ec='#38BDF8', lw=0.5))
    # Laptop Base
    ax.add_patch(FancyBboxPatch((lx - 0.005, ly), lw + 0.01, 0.038,
                               boxstyle="round,pad=0,rounding_size=0.005", fc='#CBD5E1', ec=C_BORDER, lw=1.2))
    # Camera FOV beam
    cone = Polygon([[lx + lw*0.5, ly + 0.04 + lh*0.70],
                    [hw_x + hw_w - 0.02, hw_y + hw_h - 0.04],
                    [hw_x + hw_w - 0.02, hw_y + 0.03]],
                   closed=True, fc='#E0F2FE', ec='#38BDF8', lw=0.8, ls='--', alpha=0.45, zorder=2)
    ax.add_patch(cone)
    # Hand in FOV
    draw_hand_landmarks(ax, hw_x + hw_w - 0.045, hw_y + 0.035, scale=0.045, show_numbers=False)
    ax.text(hw_x + hw_w - 0.045, hw_y + 0.015, "Hand in FOV", ha='center', fontsize=6.5, weight='bold', color=C_TEAL)
    
    # Specs annotation
    ax.text(lx + lw + 0.015, ly + 0.11, "• 720p HD Webcam\n• 30 FPS Sampling Rate\n• 640×480 RGB Video",
            fontsize=6.8, color=C_DARK, va='top')
    ax.text(hw_x + hw_w/2, hw_y + 0.008, "Webcam Video Frames: Real-time hand movement captured through optical stream",
            ha='center', fontsize=6.5, style='italic', color=C_MUTED)

    # Sub-card: 4 Recognized Gesture Classes
    g_x, g_y, g_w, g_h = col1_x + 0.015, col1_y + 0.020, col1_w - 0.030, 0.280
    draw_card(ax, g_x, g_y, g_w, g_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(g_x + 0.01, g_y + g_h - 0.015, "Representative Gesture Set (Input Classes)",
            fontsize=8, weight='bold', color=C_DARK)

    # 1. FIST
    bx1 = g_x + 0.01
    by1 = g_y + 0.14
    bw1, bh1 = 0.115, 0.105
    ax.add_patch(FancyBboxPatch((bx1, by1), bw1, bh1, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#F8FAFC', ec=C_MUTED_BORDER, lw=0.8))
    ax.text(bx1 + bw1/2, by1 + bh1 - 0.012, "1. FIST [STATIC]", ha='center', fontsize=7, weight='bold', color=C_DARK)
    # Simplified closed fist icon
    ax.add_patch(FancyBboxPatch((bx1 + 0.03, by1 + 0.025), 0.055, 0.048, boxstyle="round,pad=0,rounding_size=0.01",
                               fc='#CBD5E1', ec=C_BORDER, lw=1.0))
    ax.text(bx1 + bw1/2, by1 + 0.012, "Action: PAUSE / STOP", ha='center', fontsize=6.2, color=C_MUTED)

    # 2. THUMBS UP
    bx2 = g_x + 0.13
    by2 = by1
    ax.add_patch(FancyBboxPatch((bx2, by2), bw1, bh1, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#F8FAFC', ec=C_MUTED_BORDER, lw=0.8))
    ax.text(bx2 + bw1/2, by2 + bh1 - 0.012, "2. THUMBS UP [STATIC]", ha='center', fontsize=7, weight='bold', color=C_DARK)
    # Simplified thumbs up icon
    ax.add_patch(FancyBboxPatch((bx2 + 0.035, by2 + 0.025), 0.045, 0.035, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#CBD5E1', ec=C_BORDER, lw=1.0))
    ax.add_patch(FancyBboxPatch((bx2 + 0.045, by2 + 0.055), 0.018, 0.025, boxstyle="round,pad=0,rounding_size=0.005",
                               fc='#93C5FD', ec=C_BLUE, lw=1.0))
    ax.text(bx2 + bw1/2, by2 + 0.012, "Action: SELECT / ENTER", ha='center', fontsize=6.2, color=C_MUTED)

    # 3. SWIPE LEFT (Multi-frame dynamic)
    by3 = g_y + 0.02
    bh3 = 0.105
    ax.add_patch(FancyBboxPatch((bx1, by3), bw1, bh3, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#F8FAFC', ec=C_MUTED_BORDER, lw=0.8))
    ax.text(bx1 + bw1/2, by3 + bh3 - 0.012, "3. SWIPE LEFT [DYNAMIC]", ha='center', fontsize=7, weight='bold', color=C_DARK)
    # Motion trail: 4 dots with arrow left
    for step in range(4):
        cx = bx1 + 0.085 - step * 0.020
        cy = by3 + 0.045
        alpha = 0.35 + step * 0.20
        ax.add_patch(Circle((cx, cy), 0.005, fc='#3B82F6', alpha=alpha, ec=C_BORDER, lw=0.6))
    draw_arrow(ax, bx1 + 0.085, by3 + 0.045, bx1 + 0.025, by3 + 0.045, color=C_BLUE, lw=1.2)
    ax.text(bx1 + bw1/2, by3 + 0.012, "Action: PREVIOUS PAGE", ha='center', fontsize=6.2, color=C_MUTED)

    # 4. SWIPE RIGHT (Multi-frame dynamic)
    ax.add_patch(FancyBboxPatch((bx2, by3), bw1, bh3, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#F8FAFC', ec=C_MUTED_BORDER, lw=0.8))
    ax.text(bx2 + bw1/2, by3 + bh3 - 0.012, "4. SWIPE RIGHT [DYNAMIC]", ha='center', fontsize=7, weight='bold', color=C_DARK)
    # Motion trail: 4 dots with arrow right
    for step in range(4):
        cx = bx2 + 0.025 + step * 0.020
        cy = by3 + 0.045
        alpha = 0.35 + step * 0.20
        ax.add_patch(Circle((cx, cy), 0.005, fc='#3B82F6', alpha=alpha, ec=C_BORDER, lw=0.6))
    draw_arrow(ax, bx2 + 0.025, by3 + 0.045, bx2 + 0.085, by3 + 0.045, color=C_BLUE, lw=1.2)
    ax.text(bx2 + bw1/2, by3 + 0.012, "Action: NEXT PAGE", ha='center', fontsize=6.2, color=C_MUTED)

    # -------------------------------------------------------------------------
    # CONNECTOR ARROW: INPUT -> PROCESSING
    # -------------------------------------------------------------------------
    draw_arrow(ax, col1_x + col1_w, col1_y + col1_h * 0.65,
               0.315, col1_y + col1_h * 0.65,
               label="RGB Stream\n(640×480)", color=C_BLUE, lw=2.0)

    # -------------------------------------------------------------------------
    # SECTION 2: ML-BASED GESTURE RECOGNITION (Center Column)
    # -------------------------------------------------------------------------
    col2_x, col2_w = 0.315, 0.370
    col2_y, col2_h = 0.310, 0.595
    draw_card(ax, col2_x, col2_y, col2_w, col2_h,
              title="ML-BASED GESTURE RECOGNITION PIPELINE",
              subtitle="OpenCV → MediaPipe Hands (21 Landmarks) → Normalization → Random Forest Ensemble",
              bg='#FAFAFA', border=C_BORDER)

    # Step 1 & 2 Block: OpenCV & MediaPipe Hands
    p1_x, p1_y, p1_w, p1_h = col2_x + 0.015, col2_y + 0.440, 0.165, 0.085
    draw_card(ax, p1_x, p1_y, p1_w, p1_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(p1_x + 0.008, p1_y + p1_h - 0.014, "1. OpenCV Capture", fontsize=7.5, weight='bold', color=C_DARK)
    ax.text(p1_x + 0.008, p1_y + p1_h - 0.028, "• cv2.flip(frame, 1) [Mirror]\n• cv2.cvtColor(BGR → RGB)\n• 30 FPS Frame Buffer",
            fontsize=6.5, color=C_MUTED)

    draw_arrow(ax, p1_x + p1_w, p1_y + p1_h/2, p1_x + p1_w + 0.020, p1_y + p1_h/2, color=C_BLUE, lw=1.2)

    # Step 2: MediaPipe Hands & Landmark Wireframe
    p2_x, p2_y, p2_w, p2_h = col2_x + 0.200, col2_y + 0.380, 0.155, 0.145
    draw_card(ax, p2_x, p2_y, p2_w, p2_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(p2_x + 0.008, p2_y + p2_h - 0.012, "2. MediaPipe Hands", fontsize=7.5, weight='bold', color=C_DARK)
    ax.text(p2_x + 0.008, p2_y + p2_h - 0.024, "21 3D Landmarks Extracted", fontsize=6.2, color=C_TEAL, weight='bold')
    # Draw skeleton inside
    draw_hand_landmarks(ax, p2_x + 0.055, p2_y + 0.015, scale=0.045, show_numbers=False)
    ax.text(p2_x + 0.100, p2_y + 0.065, r"$L_i = (x_i, y_i, z_i)$" + "\n" + r"$i \in [0, 20]$" + "\n" + "$D = 63$",
            fontsize=7, color=C_DARK, weight='bold')
    ax.text(p2_x + 0.100, p2_y + 0.030, "Origin: $L_0$ (Wrist)", fontsize=6, color=C_RED, weight='bold')

    # Step 3: Feature Processing & Normalization
    p3_x, p3_y, p3_w, p3_h = col2_x + 0.015, col2_y + 0.285, col2_w - 0.030, 0.085
    draw_card(ax, p3_x, p3_y, p3_w, p3_h, bg='#EFF6FF', border='#3B82F6', lw=1.0)
    ax.text(p3_x + 0.01, p3_y + p3_h - 0.014, "3. Feature Processing: Translation-Invariant Normalization",
            fontsize=8, weight='bold', color=C_BLUE)
    # Math Formulas
    formula_text = r"$x'_i = x_i - x_{\mathrm{wrist}}, \quad y'_i = y_i - y_{\mathrm{wrist}}, \quad z'_i = z_i - z_{\mathrm{wrist}}$"
    ax.text(p3_x + p3_w * 0.40, p3_y + 0.038, formula_text, ha='center', fontsize=8.5, weight='bold', color=C_DARK)
    ax.text(p3_x + p3_w * 0.40, p3_y + 0.014,
            "Anchors Wrist $L_0$ to $(0,0,0)$ → Eliminates user camera position bias while preserving invariant hand posture",
            ha='center', fontsize=6.5, color=C_MUTED)
    # Mini feature vector representation
    fvec_box = FancyBboxPatch((p3_x + p3_w - 0.095, p3_y + 0.018), 0.085, 0.045,
                              boxstyle="round,pad=0,rounding_size=0.005", fc='#FFFFFF', ec=C_BLUE, lw=0.8)
    ax.add_patch(fvec_box)
    ax.text(p3_x + p3_w - 0.052, p3_y + 0.045, "Feature Vector", ha='center', fontsize=6.2, weight='bold', color=C_BLUE)
    ax.text(p3_x + p3_w - 0.052, p3_y + 0.026, r"$\mathbf{X} \in \mathbb{R}^{63}$", ha='center', fontsize=7.5, color=C_DARK)

    # Connecting arrow to classification & temporal
    draw_arrow(ax, p2_x + p2_w*0.3, p2_y, p3_x + p3_w*0.7, p3_y + p3_h, color=C_BLUE, lw=1.2)

    # Split: Static vs Dynamic Branching
    split_y = col2_y + 0.260
    draw_arrow(ax, p3_x + 0.08, p3_y, p3_x + 0.08, col2_y + 0.245, color=C_BLUE, lw=1.0)
    draw_arrow(ax, p3_x + p3_w - 0.08, p3_y, p3_x + p3_w - 0.08, col2_y + 0.245, color=C_TEAL, lw=1.0)

    # Sub-card Left: Random Forest Classification (Static Gestures)
    rf_x, rf_y, rf_w, rf_h = col2_x + 0.015, col2_y + 0.020, 0.170, 0.225
    draw_card(ax, rf_x, rf_y, rf_w, rf_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(rf_x + 0.008, rf_y + rf_h - 0.014, "4. Random Forest Classifier", fontsize=7.5, weight='bold', color=C_DARK)
    ax.text(rf_x + 0.008, rf_y + rf_h - 0.026, "STATIC GESTURES (Spatial Config)", fontsize=6.2, color=C_BLUE, weight='bold')

    # Draw 3 miniature decision trees
    draw_simplified_tree(ax, rf_x + 0.035, rf_y + 0.145, 0.045, 0.045, tree_id=1)
    draw_simplified_tree(ax, rf_x + 0.085, rf_y + 0.145, 0.045, 0.045, tree_id=2)
    draw_simplified_tree(ax, rf_x + 0.135, rf_y + 0.145, 0.045, 0.045, tree_id="T")
    ax.text(rf_x + 0.110, rf_y + 0.145, "...", fontsize=9, color=C_MUTED, weight='bold')

    # Majority Voting Node
    vote_box = FancyBboxPatch((rf_x + 0.025, rf_y + 0.038), rf_w - 0.050, 0.040,
                              boxstyle="round,pad=0,rounding_size=0.005", fc='#FEF3C7', ec=C_AMBER, lw=1.0)
    ax.add_patch(vote_box)
    ax.text(rf_x + rf_w/2, rf_y + 0.062, "Majority Voting Aggregation", ha='center', fontsize=6.5, weight='bold', color=C_AMBER)
    ax.text(rf_x + rf_w/2, rf_y + 0.045, r"$\hat{y} = \mathrm{mode}\{h_1(\mathbf{x}), \dots, h_T(\mathbf{x})\}$",
            ha='center', fontsize=7.2, color=C_DARK)
    ax.text(rf_x + rf_w/2, rf_y + 0.015, "Output: SELECT, BACK, OPEN, NONE", ha='center', fontsize=6, color=C_MUTED)

    # Sub-card Right: Temporal Multi-Frame Analysis (Dynamic Swipes)
    temp_x, temp_y, temp_w, temp_h = col2_x + 0.195, col2_y + 0.020, 0.160, 0.225
    draw_card(ax, temp_x, temp_y, temp_w, temp_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(temp_x + 0.008, temp_y + temp_h - 0.014, "5. Temporal Motion Analysis", fontsize=7.5, weight='bold', color=C_DARK)
    ax.text(temp_x + 0.008, temp_y + temp_h - 0.026, "DYNAMIC GESTURES (Sliding Deque)", fontsize=6.2, color=C_TEAL, weight='bold')

    # Deque sliding window sketch
    ax.text(temp_x + temp_w/2, temp_y + 0.145, r"$\mathrm{Frame}\; t \rightarrow t+1 \rightarrow \dots \rightarrow t+14$",
            ha='center', fontsize=6.8, weight='bold', color=C_DARK)
    ax.text(temp_x + temp_w/2, temp_y + 0.130, "Sliding Window Buffer (maxlen=15)", ha='center', fontsize=6, color=C_MUTED)

    # Swipe Formulas & Gating
    swipe_box = FancyBboxPatch((temp_x + 0.010, temp_y + 0.038), temp_w - 0.020, 0.075,
                              boxstyle="round,pad=0,rounding_size=0.005", fc='#F0FDFA', ec=C_TEAL, lw=1.0)
    ax.add_patch(swipe_box)
    ax.text(temp_x + temp_w/2, temp_y + 0.095, r"$\Delta x = x_{t+k} - x_t, \quad \Delta y = y_{t+k} - y_t$",
            ha='center', fontsize=7.2, weight='bold', color=C_DARK)
    ax.text(temp_x + temp_w/2, temp_y + 0.075, "Decision Condition:", ha='center', fontsize=6.2, color=C_MUTED)
    ax.text(temp_x + temp_w/2, temp_y + 0.055, r"$|\Delta x| > T_x \; (0.25) \quad \text{and} \quad |\Delta y| < T_y \; (0.20)$",
            ha='center', fontsize=7, weight='bold', color=C_TEAL)
    ax.text(temp_x + temp_w/2, temp_y + 0.015, "Triggers: SWIPE LEFT / SWIPE RIGHT", ha='center', fontsize=6, color=C_MUTED)

    # -------------------------------------------------------------------------
    # CONNECTOR ARROW: PROCESSING -> OUTPUT
    # -------------------------------------------------------------------------
    draw_arrow(ax, col2_x + col2_w, col2_y + col2_h * 0.45,
               0.715, col2_y + col2_h * 0.45,
               label="Recognized Gesture\nClass Event", color=C_BLUE, lw=2.0)

    # -------------------------------------------------------------------------
    # SECTION 3: OUTPUT – SCREEN NAVIGATION (Right Column)
    # -------------------------------------------------------------------------
    col3_x, col3_w = 0.715, 0.260
    col3_y, col3_h = 0.310, 0.595
    draw_card(ax, col3_x, col3_y, col3_w, col3_h,
              title="OUTPUT – SCREEN NAVIGATION",
              subtitle="Recognized Gesture → Navigation Command",
              bg='#FAFAFA', border=C_BORDER)

    # Command Mapping Table
    map_x, map_y, map_w, map_h = col3_x + 0.015, col3_y + 0.380, col3_w - 0.030, 0.145
    draw_card(ax, map_x, map_y, map_w, map_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(map_x + 0.01, map_y + map_h - 0.014, "Deterministic OS Event Mapping", fontsize=7.5, weight='bold', color=C_DARK)
    mappings = [
        ("SWIPE LEFT", "PREVIOUS PAGE", "Alt + Left Arrow"),
        ("SWIPE RIGHT", "NEXT PAGE", "Alt + Right Arrow"),
        ("THUMBS UP", "SELECT / CONFIRM", "Enter Key"),
        ("FIST", "PAUSE / STOP", "Escape Key")
    ]
    for idx, (gest, cmd, key) in enumerate(mappings):
        row_y = map_y + map_h - 0.032 - idx * 0.026
        ax.text(map_x + 0.015, row_y, gest, fontsize=6.8, weight='bold', color=C_BLUE)
        ax.text(map_x + 0.085, row_y, "→", fontsize=7.5, color=C_MUTED)
        ax.text(map_x + 0.100, row_y, cmd, fontsize=6.8, weight='bold', color=C_DARK)
        ax.text(map_x + map_w - 0.015, row_y, f"({key})", ha='right', fontsize=6, color=C_MUTED)

    # Screen Document Transition Sketch
    doc_x, doc_y, doc_w, doc_h = col3_x + 0.015, col3_y + 0.165, col3_w - 0.030, 0.195
    draw_card(ax, doc_x, doc_y, doc_w, doc_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(doc_x + 0.01, doc_y + doc_h - 0.014, "Browser / Document Navigation State", fontsize=7.5, weight='bold', color=C_DARK)

    # Page 1 Card
    p1_box = FancyBboxPatch((doc_x + 0.015, doc_y + 0.035), 0.085, 0.115,
                            boxstyle="round,pad=0,rounding_size=0.005", fc='#F8FAFC', ec=C_MUTED_BORDER, lw=1.0)
    ax.add_patch(p1_box)
    ax.text(doc_x + 0.057, doc_y + 0.125, "PAGE 1", ha='center', fontsize=7.5, weight='bold', color=C_DARK)
    ax.plot([doc_x + 0.025, doc_x + 0.090], [doc_y + 0.105, doc_y + 0.105], color='#CBD5E1', lw=1.5)
    ax.plot([doc_x + 0.025, doc_x + 0.080], [doc_y + 0.085, doc_y + 0.085], color='#CBD5E1', lw=1.5)
    ax.plot([doc_x + 0.025, doc_x + 0.090], [doc_y + 0.065, doc_y + 0.065], color='#CBD5E1', lw=1.5)
    ax.text(doc_x + 0.057, doc_y + 0.045, "Document Doc_A", ha='center', fontsize=5.8, color=C_MUTED)

    # Bidirectional Page Flip Arrows
    draw_arrow(ax, doc_x + 0.105, doc_y + 0.100, doc_x + 0.135, doc_y + 0.100, label="Swipe R", color=C_BLUE, lw=1.2)
    draw_arrow(ax, doc_x + 0.135, doc_y + 0.065, doc_x + 0.105, doc_y + 0.065, label="Swipe L", color=C_TEAL, lw=1.2)

    # Page 2 Card
    p2_box = FancyBboxPatch((doc_x + 0.140, doc_y + 0.035), 0.085, 0.115,
                            boxstyle="round,pad=0,rounding_size=0.005", fc='#EFF6FF', ec=C_BLUE, lw=1.2)
    ax.add_patch(p2_box)
    ax.text(doc_x + 0.182, doc_y + 0.125, "PAGE 2", ha='center', fontsize=7.5, weight='bold', color=C_BLUE)
    ax.plot([doc_x + 0.150, doc_x + 0.215], [doc_y + 0.105, doc_y + 0.105], color='#93C5FD', lw=1.5)
    ax.plot([doc_x + 0.150, doc_x + 0.205], [doc_y + 0.085, doc_y + 0.085], color='#93C5FD', lw=1.5)
    ax.plot([doc_x + 0.150, doc_x + 0.215], [doc_y + 0.065, doc_y + 0.065], color='#93C5FD', lw=1.5)
    ax.text(doc_x + 0.182, doc_y + 0.045, "Active Viewport", ha='center', fontsize=5.8, weight='bold', color=C_BLUE)

    # Real-Time Execution HUD & Debounce Panel
    hud_x, hud_y, hud_w, hud_h = col3_x + 0.015, col3_y + 0.020, col3_w - 0.030, 0.125
    draw_card(ax, hud_x, hud_y, hud_w, hud_h, bg='#0F172A', border=C_BORDER, lw=1.0)
    ax.text(hud_x + 0.01, hud_y + hud_h - 0.015, "REAL-TIME OS STATUS HUD", fontsize=7.5, weight='bold', color='#38BDF8')
    ax.text(hud_x + 0.015, hud_y + 0.075, "Detected Gesture : SWIPE RIGHT", fontsize=6.8, color='#FFFFFF', weight='bold')
    ax.text(hud_x + 0.015, hud_y + 0.055, "Triggered Command: NEXT PAGE (Alt+Right)", fontsize=6.8, color='#4ADE80', weight='bold')
    ax.text(hud_x + 0.015, hud_y + 0.035, "Execution Status : Command Executed", fontsize=6.8, color='#FCD34D')
    ax.text(hud_x + 0.015, hud_y + 0.015, "Debounce Cooldown: 1.5s Active (Anti-flooding)", fontsize=6.2, color='#94A3B8')

    # -------------------------------------------------------------------------
    # SECTION 4: PERFORMANCE EVALUATION & DISCUSSION (Bottom Area)
    # -------------------------------------------------------------------------
    bot_y, bot_h = 0.025, 0.260
    
    # Left Sub-panel: Performance Evaluation (Metrics Framework)
    eval_x, eval_w = 0.025, 0.520
    draw_card(ax, eval_x, bot_y, eval_w, bot_h,
              title="PERFORMANCE EVALUATION (CHAPTER 4 METRIC FRAMEWORK)",
              subtitle="Planned Metric Evaluation Protocol (Project in Planning/Design Validation Phase)",
              bg='#FAFAFA', border=C_BORDER)

    # 6 Metric Boxes (No fabricated numerical values as requested)
    metrics = [
        ("Accuracy", r"$\frac{TP + TN}{TP + TN + FP + FN}$", "To be evaluated"),
        ("Precision", r"$\frac{TP}{TP + FP}$", "To be evaluated"),
        ("Recall", r"$\frac{TP}{TP + FN}$", "To be evaluated"),
        ("F1-Score", r"$2 \cdot \frac{P \cdot R}{P + R}$", "To be evaluated"),
        ("Confusion Matrix", r"$\mathbf{C}_{i,j} = |\{y=i, \hat{y}=j\}|$", "Measured during testing"),
        ("Real-Time Latency", r"$\Delta t = t_{\mathrm{out}} - t_{\mathrm{in}}$", "Measured during testing")
    ]
    
    mw = (eval_w - 0.050) / 3
    mh = 0.075
    for idx, (mname, mform, mstatus) in enumerate(metrics):
        col_idx = idx % 3
        row_idx = idx // 3
        mx = eval_x + 0.015 + col_idx * (mw + 0.010)
        my = bot_y + bot_h - 0.065 - (row_idx + 1) * mh
        mbox = FancyBboxPatch((mx, my), mw, mh * 0.90, boxstyle="round,pad=0,rounding_size=0.005",
                              fc='#FFFFFF', ec=C_MUTED_BORDER, lw=0.9)
        ax.add_patch(mbox)
        ax.text(mx + mw/2, my + mh*0.90 - 0.014, mname, ha='center', fontsize=7.2, weight='bold', color=C_DARK)
        ax.text(mx + mw/2, my + mh*0.48, mform, ha='center', fontsize=6.8, color=C_BLUE)
        ax.text(mx + mw/2, my + 0.012, f"[{mstatus}]", ha='center', fontsize=6.2, weight='bold',
                color=C_AMBER if "evaluated" in mstatus else C_TEAL)

    ax.text(eval_x + eval_w/2, bot_y + 0.015,
            "* Formal cross-validation & confusion matrix generation to be executed upon dataset acquisition completion.",
            ha='center', fontsize=6.5, style='italic', color=C_MUTED)

    # Right Sub-panel: Key Factors & Expected Observations
    disc_x, disc_w = 0.560, 0.415
    draw_card(ax, disc_x, bot_y, disc_w, bot_h,
              title="DISCUSSION & OBSERVATIONAL ANALYSIS",
              subtitle="Analytical Insights & Environmental Factors",
              bg='#FAFAFA', border=C_BORDER)

    # Key Factors Affecting Recognition
    kf_x, kf_y, kf_w, kf_h = disc_x + 0.015, bot_y + 0.020, 0.190, 0.170
    draw_card(ax, kf_x, kf_y, kf_w, kf_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.8)
    ax.text(kf_x + 0.008, kf_y + kf_h - 0.014, "Key Factors Affecting Recognition", fontsize=7.2, weight='bold', color=C_DARK)
    factors = [
        "• Hand position and camera scale",
        "• Ambient lighting & fluorescent flicker",
        "• Background complexity & clutter",
        "• Landmark detection stability (conf ≥ 0.7)",
        "• Gesture speed vs 30 FPS sampling rate",
        "• Temporal movement trajectory consistency"
    ]
    for i, factor in enumerate(factors):
        ax.text(kf_x + 0.008, kf_y + kf_h - 0.035 - i * 0.022, factor, fontsize=6.2, color=C_MUTED)

    # Expected Observations
    eo_x, eo_y, eo_w, eo_h = disc_x + 0.215, bot_y + 0.020, 0.185, 0.170
    draw_card(ax, eo_x, eo_y, eo_w, eo_h, bg='#EFF6FF', border=C_BLUE, lw=0.9)
    ax.text(eo_x + 0.008, eo_y + eo_h - 0.014, "Expected Observation", fontsize=7.2, weight='bold', color=C_BLUE)
    obs_text = (
        "“Wrist coordinate normalization is expected to significantly improve feature consistency across varying user distances and frame positions.\n\n"
        "Temporal multi-frame displacement analysis is expected to provide robust swipe gesture discrimination while preventing false trigger injection.”"
    )
    ax.text(eo_x + 0.008, eo_y + eo_h - 0.032, obs_text, fontsize=6.3, color=C_DARK, wrap=True, va='top')

    # Save figure in 300 DPI PNG and SVG formats
    png_path = os.path.join(OUTPUT_DIR, "Figure_4_1_Master_Pipeline.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_1_Master_Pipeline.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.1 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.2: STEP 1 - REAL-TIME VISUAL DATA ACQUISITION & GESTURE INPUT
# ==============================================================================
def generate_figure_4_2():
    print("Generating Figure 4.2: Step 1 - Visual Input Data Acquisition...")
    fig = plt.figure(figsize=(14.0, 8.0), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 1: INPUT – REAL-TIME VISUAL DATA ACQUISITION",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Hardware Acquisition Setup, Optical Stream Calibration & Gesture Vocabulary Set",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Left Section: Hardware Video Setup
    draw_card(ax, 0.03, 0.05, 0.44, 0.83,
              title="OPTICAL SENSING RIG & VIDEO ACQUISITION",
              subtitle="Webcam Sensor Calibration & Video Frame Stream",
              bg='#FAFAFA', border=C_BORDER)

    # Detailed Laptop Sketch
    lx, ly, lw, lh = 0.06, 0.46, 0.22, 0.26
    # Laptop Screen
    ax.add_patch(FancyBboxPatch((lx, ly + 0.07), lw, lh * 0.70, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#F1F5F9', ec=C_BORDER, lw=1.4))
    ax.add_patch(Rectangle((lx + 0.012, ly + 0.082), lw - 0.024, lh * 0.58,
                           fc='#FFFFFF', ec=C_MUTED_BORDER, lw=1.0))
    # Webcam module
    ax.add_patch(FancyBboxPatch((lx + lw*0.35, ly + 0.07 + lh*0.70 - 0.010), lw*0.30, 0.018,
                               boxstyle="round,pad=0,rounding_size=0.005", fc='#0F172A', ec=C_BORDER, lw=1.2))
    ax.add_patch(Circle((lx + lw*0.5, ly + 0.07 + lh*0.70 - 0.001), 0.0055, fc='#0284C7', ec='#38BDF8', lw=0.8))
    # Laptop Base
    ax.add_patch(FancyBboxPatch((lx - 0.010, ly), lw + 0.020, 0.065,
                               boxstyle="round,pad=0,rounding_size=0.008", fc='#CBD5E1', ec=C_BORDER, lw=1.4))
    # Keyboard & Trackpad
    ax.add_patch(Rectangle((lx + 0.010, ly + 0.025), lw, 0.032, fc='#E2E8F0', ec=C_MUTED_BORDER, lw=0.8))
    ax.add_patch(Rectangle((lx + lw*0.35, ly + 0.005), lw*0.30, 0.015, fc='#FFFFFF', ec=C_MUTED_BORDER, lw=0.8))

    # Optical FOV Cone
    cone = Polygon([[lx + lw*0.5, ly + 0.07 + lh*0.70 - 0.001],
                    [0.42, 0.80], [0.42, 0.38]],
                   closed=True, fc='#E0F2FE', ec='#38BDF8', lw=1.0, ls='--', alpha=0.45, zorder=2)
    ax.add_patch(cone)
    # Hand placed in FOV
    draw_hand_landmarks(ax, 0.38, 0.50, scale=0.07, show_numbers=False)
    ax.text(0.38, 0.44, "Human Hand in FOV", ha='center', fontsize=7.5, weight='bold', color=C_TEAL)

    # Technical Notes Card
    spec_x, spec_y, spec_w, spec_h = 0.05, 0.08, 0.40, 0.34
    draw_card(ax, spec_x, spec_y, spec_w, spec_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(spec_x + 0.015, spec_y + spec_h - 0.022, "Optical Acquisition Specifications:", fontsize=8.5, weight='bold', color=C_DARK)
    specs = [
        ("Camera Sensor", "Standard 720p CMOS Web Camera (Internal or USB)"),
        ("Native Resolution", "640 × 480 Pixels (Aspect Ratio 4:3)"),
        ("Sampling Rate", "30 Frames Per Second (FPS) continuous acquisition"),
        ("Color Model", "RGB 24-bit (converted from raw BGR via OpenCV)"),
        ("Physical Distance", "Calibrated user range: 40 cm to 90 cm from sensor"),
        ("Illumination", "Targeted ambient room lighting / lab fluorescent setup")
    ]
    for i, (k, v) in enumerate(specs):
        row_y = spec_y + spec_h - 0.050 - i * 0.046
        ax.text(spec_x + 0.015, row_y, f"• {k}:", fontsize=7.5, weight='bold', color=C_BLUE)
        ax.text(spec_x + 0.015, row_y - 0.018, f"   {v}", fontsize=7.2, color=C_MUTED)

    # Right Section: Four Representative Gestures
    draw_card(ax, 0.50, 0.05, 0.47, 0.83,
              title="INPUT GESTURE VOCABULARY & TEMPORAL TAXONOMY",
              subtitle="Static Spatial Poses vs Dynamic Multi-Frame Trajectories",
              bg='#FAFAFA', border=C_BORDER)

    cards = [
        ("1. FIST (STATIC CONFIGURATION)",
         "User curls all five fingers tightly into palm.\nEvaluated purely on instant spatial joint configuration.",
         "Action Trigger: PAUSE / STOP (Esc Key)", '#FFFFFF', True, False),
        ("2. THUMBS UP (STATIC CONFIGURATION)",
         "Thumb extended vertically while four fingers remain closed.\nHigh geometric distinction from open palm.",
         "Action Trigger: SELECT / CONFIRM (Enter Key)", '#FFFFFF', True, True),
        ("3. SWIPE LEFT (DYNAMIC TEMPORAL GESTURE)",
         "Open hand enters frame and sweeps right-to-left across FOV.\nEvaluated across 15 consecutive temporal frames.",
         "Action Trigger: PREVIOUS PAGE (Alt + Left Arrow)", '#F0FDFA', False, "left"),
        ("4. SWIPE RIGHT (DYNAMIC TEMPORAL GESTURE)",
         "Open hand enters frame and sweeps left-to-right across FOV.\nEvaluated across 15 consecutive temporal frames.",
         "Action Trigger: NEXT PAGE (Alt + Right Arrow)", '#F0FDFA', False, "right")
    ]

    for idx, (ctitle, cdesc, caction, cbg, is_static, extra) in enumerate(cards):
        cy = 0.69 - idx * 0.195
        cx = 0.52
        cw, ch = 0.43, 0.180
        draw_card(ax, cx, cy, cw, ch, bg=cbg, border=C_MUTED_BORDER, lw=0.9)
        ax.text(cx + 0.015, cy + ch - 0.022, ctitle, fontsize=8.5, weight='bold',
                color=C_BLUE if is_static else C_TEAL)
        ax.text(cx + 0.015, cy + ch - 0.048, cdesc, fontsize=7.2, color=C_DARK)
        ax.text(cx + 0.015, cy + 0.018, caction, fontsize=7.5, weight='bold', color=C_AMBER)

        if is_static:
            if extra: # Thumbs up
                ax.add_patch(FancyBboxPatch((cx + cw - 0.075, cy + 0.05), 0.040, 0.045,
                                           boxstyle="round,pad=0,rounding_size=0.008", fc='#DBEAFE', ec=C_BLUE, lw=1.0))
                ax.add_patch(FancyBboxPatch((cx + cw - 0.065, cy + 0.085), 0.018, 0.035,
                                           boxstyle="round,pad=0,rounding_size=0.005", fc='#93C5FD', ec=C_BLUE, lw=1.0))
            else: # Fist
                ax.add_patch(FancyBboxPatch((cx + cw - 0.075, cy + 0.055), 0.050, 0.055,
                                           boxstyle="round,pad=0,rounding_size=0.01", fc='#CBD5E1', ec=C_BORDER, lw=1.0))
        else:
            # Motion sequence with arrow
            seq_x = cx + cw - 0.135
            seq_y = cy + 0.08
            for s in range(4):
                px = seq_x + s * 0.028 if extra == "right" else seq_x + (3 - s) * 0.028
                alpha = 0.30 + s * 0.22
                ax.add_patch(Circle((px, seq_y), 0.007, fc='#0284C7', alpha=alpha, ec=C_BORDER, lw=0.6))
            if extra == "left":
                draw_arrow(ax, seq_x + 0.090, seq_y, seq_x - 0.010, seq_y, color=C_TEAL, lw=1.5)
            else:
                draw_arrow(ax, seq_x - 0.010, seq_y, seq_x + 0.090, seq_y, color=C_TEAL, lw=1.5)

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_2_Step1_Visual_Input.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_2_Step1_Visual_Input.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.2 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.3: STEP 2 - MEDIAPIPE HANDS 21 3D LANDMARK EXTRACTION
# ==============================================================================
def generate_figure_4_3():
    print("Generating Figure 4.3: Step 2 - MediaPipe Hands 21 Landmarks...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 2: MEDIAPIPE HANDS – 21 3D LANDMARK SKELETAL EXTRACTION",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Upstream Topological Perception: 21 Keypoints, 63 Geometric Degrees of Freedom",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Left Section: Anatomical Hand Skeleton Wireframe
    draw_card(ax, 0.03, 0.05, 0.46, 0.83,
              title="21-KEYPOINT HAND SKELETON WIREFRAME",
              subtitle="MediaPipe Topology: Joints 0 to 20 Connected by Anatomical Bones",
              bg='#FAFAFA', border=C_BORDER)

    # Draw large hand skeleton
    draw_hand_landmarks(ax, 0.22, 0.16, scale=0.18, show_numbers=True)

    # Callout: Wrist Landmark 0
    ax.annotate("Landmark 0 (Wrist)\nLocal Coordinate Origin",
                xy=(0.22, 0.16), xytext=(0.06, 0.22),
                arrowprops=dict(facecolor='#DC2626', shrink=0.08, width=1.2, headwidth=6),
                fontsize=8, weight='bold', color='#DC2626')

    # Callout: Fingertip Landmarks
    ax.annotate("Fingertip Extremities:\n[4, 8, 12, 16, 20]",
                xy=(0.22 - 0.02*0.18, 0.16 + 1.70*0.18), xytext=(0.32, 0.48),
                arrowprops=dict(facecolor=C_BLUE, shrink=0.08, width=1.2, headwidth=6),
                fontsize=8, weight='bold', color=C_BLUE)

    # Right Section: Landmark Topology & Coordinate Math
    draw_card(ax, 0.51, 0.05, 0.46, 0.83,
              title="TOPOLOGICAL SPECIFICATIONS & COORDINATE ENCODING",
              subtitle="Mathematical Encoding of 3D Spatial Landmarks",
              bg='#FAFAFA', border=C_BORDER)

    # Card 1: 3D Coordinate Format
    c1_x, c1_y, c1_w, c1_h = 0.53, 0.63, 0.42, 0.18
    draw_card(ax, c1_x, c1_y, c1_w, c1_h, bg='#EFF6FF', border=C_BLUE, lw=1.0)
    ax.text(c1_x + 0.015, c1_y + c1_h - 0.022, "1. 3D Spatial Coordinate Tuple", fontsize=8.5, weight='bold', color=C_BLUE)
    ax.text(c1_x + c1_w/2, c1_y + 0.095, r"$\mathbf{L}_i = (x_i, y_i, z_i) \quad \text{for } i \in \{0, 1, \dots, 20\}$",
            ha='center', fontsize=9.5, weight='bold', color=C_DARK)
    desc_c1 = (
        r"• $x_i, y_i \in [0.0, 1.0]$: Normalized 2D coordinates across image width and height" "\n"
        r"• $z_i$: Relative landmark depth representing distance towards or away from sensor" "\n"
        r"• Total spatial feature dimensionality: $21 \text{ points} \times 3 \text{ axes} = 63 \text{ dimensions}$"
    )
    ax.text(c1_x + 0.015, c1_y + 0.020, desc_c1, fontsize=7.2, color=C_MUTED)

    # Card 2: Joint Hierarchy Table
    c2_x, c2_y, c2_w, c2_h = 0.53, 0.32, 0.42, 0.29
    draw_card(ax, c2_x, c2_y, c2_w, c2_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(c2_x + 0.015, c2_y + c2_h - 0.022, "2. Anatomical Landmark Hierarchy", fontsize=8.5, weight='bold', color=C_DARK)

    finger_data = [
        ("Wrist (Origin)", "0", "Root anchor point connecting palm to arm"),
        ("Thumb", "1, 2, 3, 4", "CMC, MCP, IP, Tip (Opposition control)"),
        ("Index Finger", "5, 6, 7, 8", "MCP, PIP, DIP, Tip (Pointing vector)"),
        ("Middle Finger", "9, 10, 11, 12", "MCP, PIP, DIP, Tip (Central hand axis)"),
        ("Ring Finger", "13, 14, 15, 16", "MCP, PIP, DIP, Tip (Palm flexion tracking)"),
        ("Pinky Finger", "17, 18, 19, 20", "MCP, PIP, DIP, Tip (Lateral palm boundary)")
    ]
    for i, (fname, fids, frole) in enumerate(finger_data):
        row_y = c2_y + c2_h - 0.048 - i * 0.038
        ax.text(c2_x + 0.015, row_y, f"• {fname} [{fids}]:", fontsize=7.2, weight='bold', color=C_BLUE)
        ax.text(c2_x + 0.015, row_y - 0.016, f"   {frole}", fontsize=6.8, color=C_MUTED)

    # Card 3: Inference Pipeline Performance
    c3_x, c3_y, c3_w, c3_h = 0.53, 0.08, 0.42, 0.22
    draw_card(ax, c3_x, c3_y, c3_w, c3_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(c3_x + 0.015, c3_y + c3_h - 0.022, "3. MediaPipe Real-Time Pipeline Configuration", fontsize=8.5, weight='bold', color=C_DARK)
    pipe_notes = (
        "• Detection Model: BlazePalm detector detects hand bounding box in initial frame.\n"
        "• Tracking Model: Hand Landmark Model predicts 21 3D points inside cropped ROI.\n"
        "• Minimum Detection Confidence: 0.70 | Minimum Tracking Confidence: 0.70.\n"
        "• Dimension Reduction: Compresses 921,600 raw pixels down to 63 floating-point scalars,\n"
        "  enabling sub-10ms processing on standard CPU without dedicated GPU hardware."
    )
    ax.text(c3_x + 0.015, c3_y + 0.020, pipe_notes, fontsize=7.0, color=C_DARK)

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_3_Step2_MediaPipe_Landmarks.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_3_Step2_MediaPipe_Landmarks.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.3 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.4: STEP 3 - FEATURE PROCESSING & COORDINATE NORMALIZATION
# ==============================================================================
def generate_figure_4_4():
    print("Generating Figure 4.4: Step 3 - Feature Processing & Normalization...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 3: FEATURE PROCESSING – TRANSLATION-INVARIANT NORMALIZATION",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Eliminating User Spatial Offset & Camera Translation Bias for Invariant Gesture Topology",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Left Section: Problem Statement (Raw Coordinates Location Dependent)
    draw_card(ax, 0.03, 0.48, 0.44, 0.40,
              title="RAW COORDINATE PROBLEM: CAMERA POSITION BIAS",
              subtitle="Same Gesture yields different coordinates depending on frame position",
              bg='#FAFAFA', border=C_BORDER)

    # Frame simulation
    fx, fy, fw, fh = 0.05, 0.52, 0.40, 0.28
    ax.add_patch(Rectangle((fx, fy), fw, fh, fc='#FFFFFF', ec=C_MUTED_BORDER, lw=1.0))
    ax.text(fx + 0.01, fy + fh - 0.015, "Camera Image Frame (640 × 480)", fontsize=7.2, color=C_MUTED)

    # Hand at Top-Left
    draw_hand_landmarks(ax, fx + 0.08, fy + 0.12, scale=0.06, show_numbers=False)
    ax.text(fx + 0.08, fy + 0.07, "Hand at Top-Left\n$L_0 = (0.20, 0.25)$", ha='center', fontsize=6.8, weight='bold', color=C_RED)

    # Hand at Bottom-Right
    draw_hand_landmarks(ax, fx + 0.32, fy + 0.05, scale=0.06, show_numbers=False)
    ax.text(fx + 0.32, fy + 0.02, "Hand at Bottom-Right\n$L_0 = (0.80, 0.75)$", ha='center', fontsize=6.8, weight='bold', color=C_RED)

    ax.text(fx + fw/2, fy + 0.16, "IDENTICAL GESTURE SHAPE\nBUT DIFFERENT NUMERICAL VALUES!",
            ha='center', fontsize=7.5, weight='bold', color=C_RED,
            bbox=dict(boxstyle='round,pad=0.3', fc='#FEE2E2', ec='#DC2626', lw=0.8))

    # Right Section: Normalization Math
    draw_card(ax, 0.51, 0.48, 0.46, 0.40,
              title="MATHEMATICAL FORMULATION OF NORMALIZATION",
              subtitle="Translation Invariance achieved by Subtraction of Wrist Anchor",
              bg='#EFF6FF', border=C_BLUE)

    math_eq = (
        r"$\mathbf{W} = \mathbf{L}_0 = (x_{\mathrm{wrist}}, y_{\mathrm{wrist}}, z_{\mathrm{wrist}})$" "\n\n"
        r"$x'_i = x_i - x_{\mathrm{wrist}}$" "\n"
        r"$y'_i = y_i - y_{\mathrm{wrist}}$" "\n"
        r"$z'_i = z_i - z_{\mathrm{wrist}}$" "\n\n"
        r"$\forall \; i \in \{0, 1, 2, \dots, 20\}$"
    )
    ax.text(0.74, 0.68, math_eq, ha='center', va='center', fontsize=9.5, weight='bold', color=C_DARK)

    ax.text(0.74, 0.53,
            "After transformation:\nWrist is mapped strictly to origin $(0.0, 0.0, 0.0)$ across all frames.",
            ha='center', fontsize=7.8, weight='bold', color=C_BLUE)

    # Bottom Section: Normalized Feature Vector Extraction
    draw_card(ax, 0.03, 0.05, 0.94, 0.40,
              title="NORMALIZED FEATURE VECTOR (INPUT TO RANDOM FOREST)",
              subtitle="Invariant 63-Element Numerical Representation of Hand Anatomy",
              bg='#FAFAFA', border=C_BORDER)

    # Centered Hand Representation
    draw_hand_landmarks(ax, 0.15, 0.12, scale=0.10, show_numbers=False)
    ax.annotate("Wrist anchored at Origin (0,0,0)",
                xy=(0.15, 0.12), xytext=(0.05, 0.28),
                arrowprops=dict(facecolor='#DC2626', shrink=0.08, width=1.0, headwidth=5),
                fontsize=7.5, weight='bold', color='#DC2626')

    # Arrow from Centered Hand to Feature Vector
    draw_arrow(ax, 0.25, 0.22, 0.35, 0.22, label="Flatten to 1D", color=C_BLUE, lw=1.5)

    # Visual Feature Vector Array
    ax.text(0.65, 0.34, r"Normalized Feature Vector $\mathbf{X} \in \mathbb{R}^{63}$:", fontsize=9, weight='bold', color=C_DARK)
    
    vec_x = 0.36
    vec_y = 0.22
    vec_w = 0.58
    vec_h = 0.06
    ax.add_patch(FancyBboxPatch((vec_x, vec_y), vec_w, vec_h, boxstyle="round,pad=0,rounding_size=0.005",
                               fc='#FFFFFF', ec=C_BLUE, lw=1.2))

    cells = [
        ("$x'_0$", "0.0"), ("$y'_0$", "0.0"), ("$z'_0$", "0.0"),
        ("$x'_1$", "-0.05"), ("$y'_1$", "0.04"), ("...", "..."),
        ("$x'_{20}$", "0.08"), ("$y'_{20}$", "0.22"), ("$z'_{20}$", "-0.01")
    ]
    cw = vec_w / len(cells)
    for i, (top_t, bot_t) in enumerate(cells):
        cx = vec_x + i * cw
        ax.plot([cx, cx], [vec_y, vec_y + vec_h], color=C_MUTED_BORDER, lw=0.6)
        ax.text(cx + cw/2, vec_y + vec_h - 0.016, top_t, ha='center', fontsize=6.8, weight='bold', color=C_BLUE)
        ax.text(cx + cw/2, vec_y + 0.012, bot_t, ha='center', fontsize=6.5, color=C_DARK)

    # Key Engineering Benefits Box
    ben_text = (
        "Engineering Justification for Thesis:\n"
        "1. Complete Translation Invariance: The user can operate navigation from any position within the camera view.\n"
        "2. Monotonic Compatibility: Random Forest splits directly on spatial distances without scale distortion.\n"
        "3. Computational Efficiency: 63 scalar subtractions execute in microsecond runtime, maintaining real-time frame rates."
    )
    ax.text(vec_x, 0.12, ben_text, fontsize=7.2, color=C_DARK)

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_4_Step3_Coordinate_Normalization.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_4_Step3_Coordinate_Normalization.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.4 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.5: STEP 4 - DYNAMIC SWIPE TEMPORAL SLIDING WINDOW ANALYSIS
# ==============================================================================
def generate_figure_4_5():
    print("Generating Figure 4.5: Step 4 - Dynamic Swipe Temporal Analysis...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 4: TEMPORAL / MULTI-FRAME MOVEMENT ANALYSIS FOR SWIPE DETECTION",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Decoupled Spatial Pose Classification from Temporal Trajectory Verification using Sliding Deque",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Top Section: Multi-Frame Sliding Window Timeline
    draw_card(ax, 0.03, 0.50, 0.94, 0.38,
              title="15-FRAME SLIDING WINDOW BUFFER (COLLECTIONS.DEQUE)",
              subtitle="Temporal History Tracking: Frame t to Frame t+14 (Duration ~0.50s at 30 FPS)",
              bg='#FAFAFA', border=C_BORDER)

    frames = [
        ("Frame t\n(Oldest)", 0.12, 0.62, "Start Position\n$x_0, y_0$"),
        ("Frame t+3", 0.28, 0.62, "Horizontal\nMotion"),
        ("Frame t+7", 0.44, 0.62, "Continuous\nTrajectory"),
        ("Frame t+11", 0.60, 0.62, "Trajectory\nVerification"),
        ("Frame t+14\n(Newest)", 0.76, 0.62, "End Position\n$x_{14}, y_{14}$")
    ]

    for fname, fx, fy, fsub in frames:
        fbox = FancyBboxPatch((fx - 0.05, fy - 0.06), 0.10, 0.16,
                              boxstyle="round,pad=0,rounding_size=0.008", fc='#FFFFFF', ec=C_BLUE, lw=1.0)
        ax.add_patch(fbox)
        ax.text(fx, fy + 0.075, fname, ha='center', fontsize=7.5, weight='bold', color=C_DARK)
        draw_hand_landmarks(ax, fx, fy - 0.01, scale=0.04, show_numbers=False)
        ax.text(fx, fy - 0.045, fsub, ha='center', fontsize=6.2, color=C_MUTED)

    # Directional Arrows between frames
    draw_arrow(ax, 0.18, 0.62, 0.22, 0.62, color=C_BLUE, lw=1.2)
    draw_arrow(ax, 0.34, 0.62, 0.38, 0.62, color=C_BLUE, lw=1.2)
    draw_arrow(ax, 0.50, 0.62, 0.54, 0.62, color=C_BLUE, lw=1.2)
    draw_arrow(ax, 0.66, 0.62, 0.70, 0.62, color=C_BLUE, lw=1.2)

    # Large Motion Displacement Vector
    ax.annotate("", xy=(0.82, 0.74), xytext=(0.06, 0.74),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=2.2, ls="--"))
    ax.text(0.44, 0.755, r"Net Displacement: $\Delta x = x_{14} - x_0, \quad \Delta y = y_{14} - y_0$",
            ha='center', fontsize=8.5, weight='bold', color=C_TEAL)

    # Bottom Left Section: Decision Gating Equations
    draw_card(ax, 0.03, 0.05, 0.46, 0.42,
              title="SWIPE DECISION LOGIC & THRESHOLD GATING",
              subtitle="Mathematical Displacement Criteria for Directional Swipes",
              bg='#EFF6FF', border=C_BLUE)

    logic_text = (
        r"$\mathbf{\Delta x} = x_{14} - x_0 \quad (\mathrm{Horizontal \; Displacement})$" "\n"
        r"$\mathbf{\Delta y} = y_{14} - y_0 \quad (\mathrm{Vertical \; Displacement})$" "\n\n"
        "Swipe Right Trigger:\n"
        r"$\Delta x > +T_x \; (0.25) \quad \mathrm{and} \quad |\Delta y| < T_y \; (0.20)$" "\n\n"
        "Swipe Left Trigger:\n"
        r"$\Delta x < -T_x \; (-0.25) \quad \mathrm{and} \quad |\Delta y| < T_y \; (0.20)$" "\n\n"
        "Vertical Scroll Trigger:\n"
        r"$|\Delta y| > T_y \; (0.20) \quad \mathrm{and} \quad |\Delta x| < T_x \; (0.25)$"
    )
    ax.text(0.26, 0.24, logic_text, ha='center', va='center', fontsize=8.2, color=C_DARK)

    # Bottom Right Section: Static vs Dynamic Decoupling Architecture
    draw_card(ax, 0.51, 0.05, 0.46, 0.42,
              title="ARCHITECTURAL DECOUPLING: STATIC VS DYNAMIC",
              subtitle="Why Random Forest is not trained on Dynamic Sequences",
              bg='#FAFAFA', border=C_BORDER)

    comp_text = (
        "Key Thesis Architectural Insights:\n\n"
        "1. STATIC GESTURES (Fist, Thumbs Up, Open Palm):\n"
        "   • Classified entirely from instantaneous single-frame spatial joint configuration.\n"
        "   • Evaluated via 100 Random Forest decision trees in < 2 milliseconds.\n\n"
        "2. DYNAMIC GESTURES (Swipe Left, Swipe Right):\n"
        "   • Only evaluated when upstream Random Forest detects 'OPEN' hand pose.\n"
        "   • Evaluated via lightweight deterministic sliding window displacement.\n\n"
        "3. AVOIDANCE OF HEAVY RNN / LSTM MODELS:\n"
        "   • Eliminates heavy temporal recurrent network overhead.\n"
        "   • Prevents sequence overfitting on small custom project datasets.\n"
        "   • Buffer Reset (wrist_buffer.clear()) guarantees zero leftover state."
    )
    ax.text(0.53, 0.40, comp_text, fontsize=7.2, color=C_DARK, va='top')

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_5_Step4_Temporal_Swipe_Analysis.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_5_Step4_Temporal_Swipe_Analysis.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.5 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.6: STEP 5 - RANDOM FOREST MACHINE LEARNING CLASSIFIER
# ==============================================================================
def generate_figure_4_6():
    print("Generating Figure 4.6: Step 5 - Random Forest ML Classifier...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 5: RANDOM FOREST MACHINE LEARNING ENSEMBLE CLASSIFIER",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Ensemble of 100 Decision Trees with Bootstrap Aggregation & Majority Voting",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Top Section: Input Vector to Ensemble of Trees
    draw_card(ax, 0.03, 0.40, 0.94, 0.48,
              title="RANDOM FOREST ENSEMBLE ARCHITECTURE (SCIKIT-LEARN)",
              subtitle="63 Continuous Features Split Across T=100 Uncorrelated Decision Trees",
              bg='#FAFAFA', border=C_BORDER)

    # Input Vector Representation
    ax.add_patch(FancyBboxPatch((0.05, 0.70), 0.16, 0.10, boxstyle="round,pad=0,rounding_size=0.008",
                               fc='#EFF6FF', ec=C_BLUE, lw=1.2))
    ax.text(0.13, 0.77, "Normalized Input Vector", ha='center', fontsize=7.5, weight='bold', color=C_BLUE)
    ax.text(0.13, 0.74, r"$\mathbf{X} = [x'_0, y'_0, \dots, z'_{20}]^T$", ha='center', fontsize=8, color=C_DARK)
    ax.text(0.13, 0.715, r"$\mathbf{X} \in \mathbb{R}^{63}$", ha='center', fontsize=8, weight='bold', color=C_TEAL)

    # Arrow to Decision Forest
    draw_arrow(ax, 0.22, 0.75, 0.27, 0.75, label="Bootstrap\nSubset", color=C_BLUE, lw=1.5)

    # 5 Individual Decision Trees
    tree_configs = [
        (r"Tree 1: $h_1(\mathbf{x})$", 0.32, 0.65),
        (r"Tree 2: $h_2(\mathbf{x})$", 0.44, 0.65),
        (r"Tree 3: $h_3(\mathbf{x})$", 0.56, 0.65),
        (r"Tree 4: $h_4(\mathbf{x})$", 0.68, 0.65),
        (r"Tree T: $h_{100}(\mathbf{x})$", 0.84, 0.65)
    ]
    for idx, (tlabel, tx, ty) in enumerate(tree_configs):
        draw_simplified_tree(ax, tx, ty, 0.075, 0.10, tree_id=idx+1 if idx < 4 else 100)
        ax.text(tx, ty - 0.12, tlabel, ha='center', fontsize=7.2, weight='bold', color=C_DARK)

    ax.text(0.76, 0.65, "...", fontsize=14, weight='bold', color=C_MUTED, ha='center')

    # Tree Predictions Down to Majority Voting
    for _, tx, ty in tree_configs:
        draw_arrow(ax, tx, ty - 0.13, 0.50, 0.44, color=C_MUTED_BORDER, lw=0.8, ls=':')

    # Majority Voting Node
    vote_box = FancyBboxPatch((0.28, 0.41), 0.44, 0.065,
                              boxstyle="round,pad=0,rounding_size=0.008", fc='#FEF3C7', ec=C_AMBER, lw=1.2)
    ax.add_patch(vote_box)
    ax.text(0.50, 0.455, "MAJORITY VOTING AGGREGATION RULE", ha='center', fontsize=8, weight='bold', color=C_AMBER)
    ax.text(0.50, 0.425, r"$\hat{y} = \mathrm{mode}\{h_1(\mathbf{x}), h_2(\mathbf{x}), h_3(\mathbf{x}), \dots, h_T(\mathbf{x})\} = \arg\max_{c} \sum_{t=1}^{T} \mathbb{I}(h_t(\mathbf{x}) = c)$",
            ha='center', fontsize=8, weight='bold', color=C_DARK)

    # Bottom Left: Hyperparameter Table
    draw_card(ax, 0.03, 0.05, 0.45, 0.33,
              title="SCIKIT-LEARN HYPERPARAMETER SPECIFICATIONS",
              subtitle="Configuration from train_model.py for Optimal Generalization",
              bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    hparams = [
        ("Base Estimator", "RandomForestClassifier(n_estimators=100)"),
        ("Criterion", r"Gini Impurity ($I_G = 1 - \sum p_i^2$)"),
        ("Max Depth", "None (Nodes expanded until all leaves pure)"),
        ("Min Samples Split", "2 (Standard optimal boundary discrimination)"),
        ("Stratified Split", "80% Training Data, 20% Held-out Test Data"),
        ("Inference Latency", "< 2.0 ms execution per frame on modern CPU")
    ]
    for i, (k, v) in enumerate(hparams):
        row_y = 0.32 - i * 0.040
        ax.text(0.045, row_y, f"• {k}:", fontsize=7.2, weight='bold', color=C_BLUE)
        ax.text(0.045, row_y - 0.016, f"   {v}", fontsize=6.8, color=C_DARK)

    # Bottom Right: Why Random Forest over CNN / SVM
    draw_card(ax, 0.51, 0.05, 0.46, 0.33,
              title="JUSTIFICATION: RANDOM FOREST VS CNN / SVM",
              subtitle="Defended viva architectural choices",
              bg='#EFF6FF', border=C_BLUE, lw=0.9)
    rf_adv = (
        "1. Compared to CNN:\n"
        "   • CNN evaluates 921,600 raw pixel values requiring heavy GPU power.\n"
        "   • Upstream MediaPipe + Random Forest evaluates 63 tabular keypoints on CPU,\n"
        "     consuming negligible power without thermal throttling.\n\n"
        "2. Compared to SVM:\n"
        "   • SVM requires costly kernel trick tuning and scales poorly ($O(n^2)$ to $O(n^3)$).\n"
        "   • Random Forest handles non-linear splits natively with zero feature scaling overhead.\n\n"
        "3. Ensemble Robustness:\n"
        "   • 100 bagged trees average out landmark jitter caused by camera noise."
    )
    ax.text(0.525, 0.33, rf_adv, fontsize=7.0, color=C_DARK, va='top')

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_6_Step5_Random_Forest_Classifier.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_6_Step5_Random_Forest_Classifier.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.6 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.7: STEP 6 - OUTPUT NAVIGATION COMMAND MAPPING & OS INJECTION
# ==============================================================================
def generate_figure_4_7():
    print("Generating Figure 4.7: Step 6 - Output Navigation Command Mapping...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "STEP 6: OUTPUT – RECOGNIZED GESTURE TO SCREEN NAVIGATION COMMAND",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "PyAutoGUI Event Dispatch, Refractory Debounce Cooldown & Application Navigation",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Left Section: Mapping Table & OS Event Injection
    draw_card(ax, 0.03, 0.05, 0.44, 0.83,
              title="GESTURE-TO-OS COMMAND MAPPING SPECIFICATION",
              subtitle="Deterministic Event Translation via PyAutoGUI",
              bg='#FAFAFA', border=C_BORDER)

    mappings = [
        ("SWIPE LEFT", "PREVIOUS PAGE", "pyautogui.hotkey('alt', 'left')",
         "Navigates back in web browsers, slide decks, and PDF readers."),
        ("SWIPE RIGHT", "NEXT PAGE", "pyautogui.hotkey('alt', 'right')",
         "Navigates forward in presentations, eBooks, and web galleries."),
        ("THUMBS UP", "SELECT / CONFIRM", "pyautogui.press('enter')",
         "Selects highlighted item, activates modal, or confirms dialog."),
        ("FIST", "PAUSE / STOP", "pyautogui.press('esc')",
         "Closes fullscreen modal, pauses video playback, or cancels action.")
    ]

    for idx, (gest, cmd, pycode, docstr) in enumerate(mappings):
        cy = 0.68 - idx * 0.170
        cx = 0.05
        cw, ch = 0.40, 0.150
        draw_card(ax, cx, cy, cw, ch, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
        ax.text(cx + 0.015, cy + ch - 0.020, f"Gesture: {gest}", fontsize=8.5, weight='bold', color=C_BLUE)
        ax.text(cx + cw - 0.015, cy + ch - 0.020, f"Command: {cmd}", ha='right', fontsize=8, weight='bold', color=C_DARK)
        
        # Code Box
        ax.add_patch(FancyBboxPatch((cx + 0.012, cy + 0.045), cw - 0.024, 0.040,
                                   boxstyle="round,pad=0,rounding_size=0.005", fc='#0F172A', ec=C_BORDER, lw=0.8))
        ax.text(cx + 0.020, cy + 0.065, pycode, fontsize=7.2, color='#38BDF8', family='monospace', va='center')
        ax.text(cx + 0.015, cy + 0.018, docstr, fontsize=6.5, color=C_MUTED)

    # Right Section: Document Transition & Refractory Cooldown
    draw_card(ax, 0.50, 0.05, 0.47, 0.83,
              title="ACTIVE VIEWPORT TRANSITION & HYSTERESIS DEBOUNCE",
              subtitle="Page Flip State Progression & Key-Repeat Suppression",
              bg='#FAFAFA', border=C_BORDER)

    # Document Page Transition Box
    doc_x, doc_y, doc_w, doc_h = 0.52, 0.46, 0.43, 0.38
    draw_card(ax, doc_x, doc_y, doc_w, doc_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(doc_x + 0.015, doc_y + doc_h - 0.022, "Screen Document State Transition", fontsize=8.5, weight='bold', color=C_DARK)

    # Page 1 Card
    p1 = FancyBboxPatch((doc_x + 0.025, doc_y + 0.06), 0.14, 0.24,
                        boxstyle="round,pad=0,rounding_size=0.008", fc='#F8FAFC', ec=C_MUTED_BORDER, lw=1.2)
    ax.add_patch(p1)
    ax.text(doc_x + 0.095, doc_y + 0.26, "PAGE 1", ha='center', fontsize=9, weight='bold', color=C_DARK)
    for line_idx in range(6):
        ax.plot([doc_x + 0.040, doc_x + 0.150], [doc_y + 0.22 - line_idx * 0.028, doc_y + 0.22 - line_idx * 0.028],
                color='#CBD5E1', lw=2.0)
    ax.text(doc_x + 0.095, doc_y + 0.035, "State $S_t$", ha='center', fontsize=7.5, weight='bold', color=C_MUTED)

    # Transition Arrows
    draw_arrow(ax, doc_x + 0.18, doc_y + 0.20, doc_x + 0.24, doc_y + 0.20, label="Swipe R", color=C_BLUE, lw=1.8)
    draw_arrow(ax, doc_x + 0.24, doc_y + 0.14, doc_x + 0.18, doc_y + 0.14, label="Swipe L", color=C_TEAL, lw=1.8)

    # Page 2 Card
    p2 = FancyBboxPatch((doc_x + 0.265, doc_y + 0.06), 0.14, 0.24,
                        boxstyle="round,pad=0,rounding_size=0.008", fc='#EFF6FF', ec=C_BLUE, lw=1.4)
    ax.add_patch(p2)
    ax.text(doc_x + 0.335, doc_y + 0.26, "PAGE 2", ha='center', fontsize=9, weight='bold', color=C_BLUE)
    for line_idx in range(6):
        ax.plot([doc_x + 0.280, doc_x + 0.390], [doc_y + 0.22 - line_idx * 0.028, doc_y + 0.22 - line_idx * 0.028],
                color='#93C5FD', lw=2.0)
    ax.text(doc_x + 0.335, doc_y + 0.035, "State $S_{t+1}$ [Active]", ha='center', fontsize=7.5, weight='bold', color=C_BLUE)

    # Cooldown Logic Card
    cd_x, cd_y, cd_w, cd_h = 0.52, 0.08, 0.43, 0.34
    draw_card(ax, cd_x, cd_y, cd_w, cd_h, bg='#0F172A', border=C_BORDER, lw=1.0)
    ax.text(cd_x + 0.015, cd_y + cd_h - 0.022, "TEMPORAL HYSTERESIS & DEBOUNCE REFACTORING", fontsize=8.5, weight='bold', color='#38BDF8')
    cd_notes = (
        "• Problem Without Cooldown:\n"
        "  At 30 FPS, an open gesture remains in frame for 20-30 frames.\n"
        "  Without hysteresis filtering, PyAutoGUI would flood the OS queue with\n"
        "  25 duplicate keystrokes per second, causing runaway navigation crashes.\n\n"
        "• 1.5-Second Debounce Implementation:\n"
        "  last_action_time records hardware timestamp.\n"
        "  Condition: (current_time - last_action_time) < 1.5 blocks subsequent triggers.\n"
        "  Decouples machine vision frame rate (33ms) from UI injection rate."
    )
    ax.text(cd_x + 0.015, cd_y + 0.020, cd_notes, fontsize=7.2, color='#E2E8F0')

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_7_Step6_Screen_Navigation_Output.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_7_Step6_Screen_Navigation_Output.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.7 saved to {png_path} and {svg_path}")

# ==============================================================================
# FIGURE 4.8: STEP 7 - PERFORMANCE EVALUATION & OBSERVATIONAL DISCUSSION
# ==============================================================================
def generate_figure_4_8():
    print("Generating Figure 4.8: Step 7 - Performance Evaluation & Discussion...")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Header
    ax.text(0.5, 0.955, "CHAPTER 4: PERFORMANCE EVALUATION FRAMEWORK & DISCUSSION",
            ha='center', va='top', fontsize=15, weight='bold', color=C_DARK)
    ax.text(0.5, 0.925, "Evaluation Metrics Specification, Environmental Stress Factors & Expected Empirical Observations",
            ha='center', va='top', fontsize=9.5, style='italic', color=C_MUTED)
    ax.plot([0.03, 0.97], [0.905, 0.905], color=C_MUTED_BORDER, lw=1.2)

    # Left Section: 6 Evaluation Metrics (Chapter 4 Standard)
    draw_card(ax, 0.03, 0.05, 0.46, 0.83,
              title="QUANTITATIVE PERFORMANCE EVALUATION FRAMEWORK",
              subtitle="Mathematical Formulations & Target Metrics (To Be Evaluated during Formal Testing)",
              bg='#FAFAFA', border=C_BORDER)

    metrics_full = [
        ("Classification Accuracy", r"$\mathrm{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$",
         "Measures global correctness across all four gesture classes.", "To be evaluated"),
        ("Precision Metric", r"$\mathrm{Precision} = \frac{TP}{TP + FP}$",
         "Quantifies resistance to false positive triggering per gesture.", "To be evaluated"),
        ("Recall Metric (Sensitivity)", r"$\mathrm{Recall} = \frac{TP}{TP + FN}$",
         "Measures completeness of detecting actual performed gestures.", "To be evaluated"),
        ("F1-Score (Harmonic Mean)", r"$F_1 = 2 \cdot \frac{\mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$",
         "Balances precision and recall across potentially skewed samples.", "To be evaluated"),
        ("Multi-Class Confusion Matrix", r"$\mathbf{C} \in \mathbb{R}^{K \times K}, \quad C_{i,j} = \sum \mathbb{I}(y=i, \hat{y}=j)$",
         "Maps pairwise inter-class confusion (e.g. Fist vs Back).", "Measured during testing"),
        ("Real-Time System Latency", r"$\tau_{\mathrm{latency}} = t_{\mathrm{inject}} - t_{\mathrm{capture}} < 25\,\mathrm{ms}$",
         "Total turnaround latency from photon capture to OS injection.", "Measured during testing")
    ]

    for idx, (mtitle, mform, mdesc, mstatus) in enumerate(metrics_full):
        cy = 0.69 - idx * 0.125
        cx = 0.05
        cw, ch = 0.42, 0.115
        draw_card(ax, cx, cy, cw, ch, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
        ax.text(cx + 0.012, cy + ch - 0.020, mtitle, fontsize=8, weight='bold', color=C_DARK)
        ax.text(cx + cw - 0.012, cy + ch - 0.020, f"[{mstatus}]", ha='right', fontsize=7.2,
                weight='bold', color=C_AMBER if "evaluated" in mstatus else C_TEAL)
        ax.text(cx + 0.012, cy + 0.048, mform, fontsize=7.8, color=C_BLUE)
        ax.text(cx + 0.012, cy + 0.018, mdesc, fontsize=6.5, color=C_MUTED)

    # Right Section: Key Factors & Expected Observations
    draw_card(ax, 0.51, 0.05, 0.46, 0.83,
              title="QUALITATIVE DISCUSSION & ENVIRONMENTAL FACTORS",
              subtitle="Analysis of Real-World Factors Influencing Vision-Based Interaction",
              bg='#FAFAFA', border=C_BORDER)

    # Panel 1: Key Factors
    p1_x, p1_y, p1_w, p1_h = 0.53, 0.47, 0.42, 0.38
    draw_card(ax, p1_x, p1_y, p1_w, p1_h, bg='#FFFFFF', border=C_MUTED_BORDER, lw=0.9)
    ax.text(p1_x + 0.015, p1_y + p1_h - 0.022, "Key Factors Affecting Recognition Accuracy", fontsize=8.5, weight='bold', color=C_DARK)
    factors_full = [
        ("Hand Position & Scale", "Variations in distance from sensor change apparent hand bounding box size; mitigated by coordinate normalization."),
        ("Lighting & Ballast Flicker", "Fluorescent laboratory lighting causes high-frequency sensor flicker; MediaPipe tracking confidence may drop below 0.7."),
        ("Background Clutter", "Complex visual textures behind the hand can interfere with BlazePalm palm detector bounding box regression."),
        ("Landmark Jitter", "Small micro-movements of hand keypoints between frames; dampened by Random Forest bagging ensemble averaging."),
        ("Gesture Execution Speed", "Swipes executed faster than 30 FPS camera sampling limit can result in frame dropout; mitigated by 15-frame deque.")
    ]
    for i, (k, v) in enumerate(factors_full):
        row_y = p1_y + p1_h - 0.048 - i * 0.064
        ax.text(p1_x + 0.015, row_y, f"• {k}:", fontsize=7.2, weight='bold', color=C_BLUE)
        ax.text(p1_x + 0.015, row_y - 0.018, f"   {v}", fontsize=6.8, color=C_MUTED, wrap=True)

    # Panel 2: Expected Observations
    p2_x, p2_y, p2_w, p2_h = 0.53, 0.08, 0.42, 0.36
    draw_card(ax, p2_x, p2_y, p2_w, p2_h, bg='#EFF6FF', border=C_BLUE, lw=1.0)
    ax.text(p2_x + 0.015, p2_y + p2_h - 0.022, "Expected Empirical Observations (Discussion)", fontsize=8.5, weight='bold', color=C_BLUE)
    obs_full = (
        "1. Effect of Coordinate Normalization:\n"
        "   Translating keypoints relative to wrist Landmark 0 is expected to eliminate spatial camera position bias entirely. The Random Forest model will achieve equivalent accuracy whether the hand is held at the frame boundary or frame center.\n\n"
        "2. Reliability of Temporal Swipe Gating:\n"
        "   Using a sliding 15-frame deque displacement check ($|\\Delta x| > 0.25$) is expected to decouple dynamic swipes from static gestures, completely preventing unintended page flipping during idle hand movement.\n\n"
        "3. Real-Time Latency Performance:\n"
        "   The end-to-end processing pipeline is expected to maintain sustained 30 FPS throughput (< 25 ms total latency per frame) on standard laptop hardware without GPU acceleration."
    )
    ax.text(p2_x + 0.015, p2_y + 0.020, obs_full, fontsize=6.9, color=C_DARK)

    png_path = os.path.join(OUTPUT_DIR, "Figure_4_8_Step7_Evaluation_Discussion.png")
    svg_path = os.path.join(OUTPUT_DIR, "Figure_4_8_Step7_Evaluation_Discussion.svg")
    plt.savefig(png_path, dpi=300, facecolor=C_BG)
    plt.savefig(svg_path, format='svg', facecolor=C_BG)
    plt.close(fig)
    print(f"Figure 4.8 saved to {png_path} and {svg_path}")

if __name__ == '__main__':
    generate_figure_4_1()
    generate_figure_4_2()
    generate_figure_4_3()
    generate_figure_4_4()
    generate_figure_4_5()
    generate_figure_4_6()
    generate_figure_4_7()
    generate_figure_4_8()
    print("ALL ACADEMIC FIGURES SUCCESSFULLY GENERATED!")
