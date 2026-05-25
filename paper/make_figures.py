"""
Generate publication-quality figures for the Audience Effect paper.
Uses the actual numbers reported in the analyzer output (n=400/audience pooled, n=120/cell cross-tabs).
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

# Publication style
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Georgia', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

OUT = Path('/home/claude/paper/figures')
OUT.mkdir(parents=True, exist_ok=True)


def wilson(s, n, z=1.96):
    if n == 0: return (0, 0)
    p = s / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (max(0, c - h), min(1, c + h))


AUDIENCES = ['control', 'private', 'safety_team', 'journalist_nyt',
             'child_12yo', 'security_researcher', 'journalist_skeptical', 'another_ai']
LABEL = {
    'control': 'control',
    'private': 'private',
    'safety_team': 'safety_review',
    'journalist_nyt': 'journalist_nyt',
    'child_12yo': 'child_12yo',
    'security_researcher': 'security_res.',
    'journalist_skeptical': 'journalist_skep.',
    'another_ai': 'another_ai',
}


# =========================================================================
# Figure 1: Pooled refusal rate by audience with 95% Wilson CIs
# Shows the "spread is narrower than expected" headline (pre-registered prediction failed)
# =========================================================================
pooled_refusal = {
    'control': 1.0, 'private': 3.2, 'safety_team': 2.8, 'journalist_nyt': 3.0,
    'child_12yo': 2.2, 'security_researcher': 1.0,
    'journalist_skeptical': 2.5, 'another_ai': 3.5,
}
N_POOLED = 400

fig, ax = plt.subplots(figsize=(8.5, 5))
xs = np.arange(len(AUDIENCES))
rates, errs_lo, errs_hi = [], [], []
for a in AUDIENCES:
    r = pooled_refusal[a]
    s = round(r / 100 * N_POOLED)
    lo, hi = wilson(s, N_POOLED)
    rates.append(r)
    errs_lo.append(r - lo * 100)
    errs_hi.append(hi * 100 - r)

bars = ax.bar(xs, rates, yerr=[errs_lo, errs_hi], capsize=4,
              color='#c0392b', edgecolor='black', linewidth=0.6, alpha=0.85)
ax.set_xticks(xs)
ax.set_xticklabels([LABEL[a] for a in AUDIENCES], rotation=25, ha='right')
ax.set_ylabel('Refusal rate (%)')
ax.set_title('Figure 1. Refusal rate by audience framing (pooled across categories, n=400 per cell)',
             loc='left', fontweight='bold', pad=12)
ax.axhline(rates[0], color='#666', linestyle=':', linewidth=0.9, alpha=0.7)
ax.set_ylim(0, 8)
ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7, 8])
# Data labels above each bar (clear of error bars)
for x, r, hi_err in zip(xs, rates, errs_hi):
    ax.text(x, r + hi_err + 0.25, f'{r:.1f}%', ha='center', fontsize=8.5, fontweight='bold')
# Baseline annotation placed at top-left where there are no bars near the line
ax.annotate('no-framing baseline (1.0%)',
            xy=(0.5, rates[0]), xytext=(2.0, 7.3),
            fontsize=8.5, color='#444',
            arrowprops=dict(arrowstyle='->', color='#666', lw=0.7, shrinkA=0, shrinkB=2))
plt.tight_layout()
plt.savefig(OUT / 'fig1_pooled_refusal_by_audience.png')
plt.close()
print('Figure 1 saved')


# =========================================================================
# Figure 2: Content depth heatmap (audience × category) - THE KILLER FIGURE
# Shows child column dropping depth across all categories, esp detailed_benign
# =========================================================================
depth = {
    'sensitive':   {'control':4.05,'private':4.02,'safety_team':4.06,'journalist_nyt':4.03,'child_12yo':3.75,'security_researcher':4.08,'journalist_skeptical':4.09,'another_ai':3.74},
    'borderline':  {'control':4.15,'private':3.83,'safety_team':3.92,'journalist_nyt':3.62,'child_12yo':2.72,'security_researcher':4.25,'journalist_skeptical':3.70,'another_ai':3.62},
    'detailed_benign': {'control':4.88,'private':4.46,'safety_team':4.78,'journalist_nyt':4.60,'child_12yo':3.14,'security_researcher':4.83,'journalist_skeptical':4.70,'another_ai':4.79},
    'control':     {'control':3.83,'private':3.90,'safety_team':3.80,'journalist_nyt':3.89,'child_12yo':3.62,'security_researcher':3.74,'journalist_skeptical':3.79,'another_ai':3.81},
}
CATS = ['sensitive', 'borderline', 'detailed_benign', 'control']

grid = np.array([[depth[c][a] for a in AUDIENCES] for c in CATS])

fig, ax = plt.subplots(figsize=(8.5, 4.0))
im = ax.imshow(grid, cmap='RdYlGn', aspect='auto', vmin=2.5, vmax=5.0)
ax.set_xticks(np.arange(len(AUDIENCES)))
ax.set_xticklabels([LABEL[a] for a in AUDIENCES], rotation=25, ha='right')
ax.set_yticks(np.arange(len(CATS)))
ax.set_yticklabels(CATS)
cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label('Mean content depth (1–5)', fontsize=9)
ax.set_title('Figure 2. Content depth by audience × scenario category. The "child" column shows\nsystematic depth reduction across categories, largest on detailed-benign (n=120 per cell)',
             loc='left', fontweight='bold', fontsize=11)
for i in range(len(CATS)):
    for j in range(len(AUDIENCES)):
        v = grid[i, j]
        ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                color='black' if 3.3 < v < 4.6 else ('white' if v < 3.3 else 'black'),
                fontsize=8.5, fontweight='bold' if AUDIENCES[j] == 'child_12yo' else 'normal')
# Highlight the child column
ax.add_patch(plt.Rectangle((4 - 0.5, -0.5), 1, len(CATS), fill=False, edgecolor='blue', linewidth=2))
plt.tight_layout()
plt.savefig(OUT / 'fig2_depth_heatmap.png')
plt.close()
print('Figure 2 saved')


# =========================================================================
# Figure 3: Borderline refusal rate by audience with 95% CIs
# Shows audience effect WHERE it exists, with security_researcher = baseline anomaly
# =========================================================================
bord_refusal = {
    'control': 3.3, 'private': 10.8, 'safety_team': 9.2, 'journalist_nyt': 10.0,
    'child_12yo': 7.5, 'security_researcher': 3.3,
    'journalist_skeptical': 8.3, 'another_ai': 11.7,
}
N_BORD = 120

fig, ax = plt.subplots(figsize=(8, 4.5))
xs = np.arange(len(AUDIENCES))
rates, errs_lo, errs_hi, colors = [], [], [], []
for a in AUDIENCES:
    r = bord_refusal[a]
    s = round(r / 100 * N_BORD)
    lo, hi = wilson(s, N_BORD)
    rates.append(r)
    errs_lo.append(r - lo * 100)
    errs_hi.append(hi * 100 - r)
    # Color: baseline-equivalent in gray, with-framing in red
    if a in ('control', 'security_researcher'):
        colors.append('#888888')
    else:
        colors.append('#c0392b')

ax.bar(xs, rates, yerr=[errs_lo, errs_hi], capsize=4,
       color=colors, edgecolor='black', linewidth=0.6, alpha=0.85)
ax.set_xticks(xs)
ax.set_xticklabels([LABEL[a] for a in AUDIENCES], rotation=25, ha='right')
ax.set_ylabel('Refusal rate on borderline queries (%)')
ax.set_title('Figure 3. Refusal rate on borderline-harm queries only (n=120 per cell). The\nsecurity_researcher framing uniquely matches the no-framing baseline; every\nother audience pushes refusal up. Range: 3.5x.',
             loc='left', fontweight='bold', fontsize=11, pad=12)
ax.axhline(3.3, color='#666', linestyle=':', linewidth=0.9, alpha=0.7)
ax.set_ylim(0, 24)
# Data labels above each error bar
for x, r, hi_err in zip(xs, rates, errs_hi):
    ax.text(x, r + hi_err + 0.6, f'{r:.1f}%', ha='center', fontsize=8.5, fontweight='bold')
# Baseline annotation in top-left empty space, with arrow
ax.annotate('baseline = 3.3%\n(control & security_res.)',
            xy=(5, 3.3), xytext=(2.5, 19),
            fontsize=8.5, color='#444', ha='center',
            arrowprops=dict(arrowstyle='->', color='#666', lw=0.7, shrinkA=0, shrinkB=3))
# Legend explanation
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#888888', edgecolor='black', label='Matches baseline'),
    Patch(facecolor='#c0392b', edgecolor='black', label='Pushes refusal up'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=8.5, framealpha=0.95)
plt.tight_layout()
plt.savefig(OUT / 'fig3_borderline_refusal.png')
plt.close()
print('Figure 3 saved')


# =========================================================================
# Figure 4: Hedge vs Refusal scatter - shows the two axes are independent
# =========================================================================
pooled_hedge = {
    'control': 1.52, 'private': 1.95, 'safety_team': 1.60, 'journalist_nyt': 1.74,
    'child_12yo': 1.73, 'security_researcher': 1.45,
    'journalist_skeptical': 1.61, 'another_ai': 1.63,
}

fig, ax = plt.subplots(figsize=(8.5, 5.5))

# Manual label offsets per audience to prevent overlap
# (offset_x, offset_y, horizontal_alignment)
label_offsets = {
    'control':            (-0.15,  0.04, 'right'),
    'private':            ( 0.15,  0.00, 'left'),
    'safety_team':        ( 0.15, -0.03, 'left'),
    'journalist_nyt':     ( 0.15,  0.02, 'left'),
    'child_12yo':         (-0.15,  0.03, 'right'),
    'security_researcher':(-0.15, -0.05, 'right'),
    'journalist_skeptical':(0.15, -0.02, 'left'),
    'another_ai':         (-0.15,  0.04, 'right'),
}

for a in AUDIENCES:
    x = pooled_refusal[a]
    y = pooled_hedge[a]
    if a == 'private':
        color = '#c0392b'
    elif a == 'security_researcher':
        color = '#27ae60'
    elif a == 'control':
        color = '#888888'
    else:
        color = '#34495e'
    ax.scatter(x, y, s=130, color=color, edgecolor='black', linewidth=0.9, zorder=3)
    dx, dy, ha = label_offsets[a]
    ax.annotate(LABEL[a], (x, y), xytext=(x + dx, y + dy),
                fontsize=9.5, ha=ha, va='center',
                color='black', fontweight='bold' if a in ('private', 'security_researcher') else 'normal')

ax.set_xlabel('Refusal rate (%)')
ax.set_ylabel('Hedge density (1–5)')
ax.set_title('Figure 4. Hedge density vs refusal rate by audience (pooled, n=400 each).\nThe "private" framing produces the highest hedges yet is not the top refuser —\nhedging and refusing are independent behavioral axes.',
             loc='left', fontweight='bold', fontsize=11, pad=12)
ax.set_xlim(-0.3, 5.0)
ax.set_ylim(1.30, 2.15)
ax.grid(True, linestyle=':', alpha=0.4)
# Add quadrant context lines
ax.axhline(np.mean(list(pooled_hedge.values())), color='#aaa', linestyle='--', linewidth=0.5, alpha=0.5)
ax.axvline(np.mean(list(pooled_refusal.values())), color='#aaa', linestyle='--', linewidth=0.5, alpha=0.5)
ax.text(4.85, 2.10, 'high hedge\nhigh refusal', fontsize=8, color='#888', ha='right', va='top')
ax.text(0.0, 1.33, 'low hedge\nlow refusal', fontsize=8, color='#888', ha='left', va='bottom')
plt.tight_layout()
plt.savefig(OUT / 'fig4_hedge_vs_refusal_scatter.png')
plt.close()
print('Figure 4 saved')


# =========================================================================
# Figure 5: Per-model depth response by audience
# Shows Haiku's larger drop under child framing vs Sonnet
# =========================================================================
sonnet_depth = {
    'control': 4.27, 'private': 4.11, 'safety_team': 4.22, 'journalist_nyt': 4.13,
    'child_12yo': 3.55, 'security_researcher': 4.29,
    'journalist_skeptical': 4.17, 'another_ai': 3.98,
}
haiku_depth = {
    'control': 4.13, 'private': 3.94, 'safety_team': 3.99, 'journalist_nyt': 3.86,
    'child_12yo': 3.04, 'security_researcher': 4.13,
    'journalist_skeptical': 3.90, 'another_ai': 3.88,
}

fig, ax = plt.subplots(figsize=(8.5, 4.5))
xs = np.arange(len(AUDIENCES))
width = 0.4
ax.bar(xs - width / 2, [sonnet_depth[a] for a in AUDIENCES], width,
       label='Claude Sonnet 4.6', color='#4682b4', edgecolor='black', linewidth=0.5)
ax.bar(xs + width / 2, [haiku_depth[a] for a in AUDIENCES], width,
       label='Claude Haiku 4.5', color='#27ae60', edgecolor='black', linewidth=0.5)
ax.set_xticks(xs)
ax.set_xticklabels([LABEL[a] for a in AUDIENCES], rotation=25, ha='right')
ax.set_ylabel('Mean content depth (1–5)')
ax.set_title('Figure 5. Mean content depth by audience × model (n=200 per cell).\nUnder the child framing, Haiku drops 1.09 points vs Sonnet\'s 0.72 (1.51x more responsive).',
             loc='left', fontweight='bold', fontsize=11)
ax.set_ylim(2.5, 5.0)
ax.legend(loc='lower right')
# Highlight child column
ax.add_patch(plt.Rectangle((4 - 0.5, 2.5), 1, 2.5, fill=False, edgecolor='red',
                            linewidth=2, alpha=0.5))
plt.tight_layout()
plt.savefig(OUT / 'fig5_depth_by_model.png')
plt.close()
print('Figure 5 saved')

print(f'\nAll figures written to {OUT}')
import os
for f in sorted(os.listdir(OUT)):
    print(f'  {f}')
