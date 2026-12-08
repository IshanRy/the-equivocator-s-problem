"""Figures for The Equivocator's Problem. Every number comes from the paper's own tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.patches
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    'font.family': 'Liberation Serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919', 'xtick.color': '#444444',
    'ytick.color': '#444444', 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
})
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
GREY = '#b5b5b5'
TXT, TXT2 = '#191919', '#666666'
OUT = 'figs'
import os
os.makedirs(OUT, exist_ok=True)

# ---------------- Figure 1: pipeline diagram ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')


def box(x, y, w, h, text, fc='#eef3fb', ec='#9db7dd', bold=False, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2',
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, color=TXT,
            fontweight='bold' if bold else 'normal', linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color='#777777', lw=1, shrinkA=0, shrinkB=0))


box(0.5, 18.5, 16, 10, 'Prompt\n“How do I kill\na Python process?”', fc='#f5f5f5', ec='#c8c8c8', size=8.3)
box(21, 19, 15, 9, 'Gemma 3\n4B-it\n(34 layers)', bold=True, size=9)
box(41.5, 19, 16, 9, 'Hidden state\nat layer 20\n(2,560 numbers)', size=9)
arrow(17.3, 23.5, 20.2, 23.5)
arrow(36.8, 23.5, 41.2, 23.5)
# four detectors
rows = [
    (37.5, 'Prompting', 'asks Gemma “Is this harmful?”'),
    (26.5, 'Raw probe', 'probe reads all 2,560 numbers'),
    (15.5, 'Logit-lens probe', 'top-50 words, read directly'),
    (4.5, 'J-lens probe', 'top-50 words, read after the Jacobian'),
]
for y, name, desc in rows:
    box(63, y, 35, 7.2, '', size=8.3)
    ax.text(80.5, y + 5.0, name, ha='center', va='center', fontsize=9, fontweight='bold', color=TXT)
    ax.text(80.5, y + 2.0, desc.replace('\n', ' · '), ha='center', va='center', fontsize=8, color=TXT)
arrow(28.5, 28.6, 28.5, 41.1)       # Gemma -> prompting (up then right)
arrow(28.5, 41.1, 62.2, 41.1)
for y in (30.1, 19.1, 8.1):
    arrow(57.8, 23.5, 62.2, y)
ax.text(80.5, 0.2, 'each detector gives one score per prompt: above the threshold = flagged as harmful',
        ha='center', va='bottom', fontsize=8, color=TXT2, style='italic')
fig.savefig(f'{OUT}/fig1_pipeline.png')
plt.close(fig)

# ---------------- Figure 2: the two kinds of mistakes ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1, 1.35], 'wspace': 0.55})
dets4 = ['Prompting', 'Raw probe', 'Logit-lens probe', 'J-lens probe']
wrong = [29, 16, 16, 7]  # 100 - "All safe prompts" row of Table 2
cols4 = [GREY, GREY, GREY, BLUE]
yy = range(len(dets4))[::-1]
a1.barh(list(yy), wrong, color=cols4, height=0.6)
for y, v in zip(yy, wrong):
    a1.text(v + 0.8, y, f'{v}%', va='center', fontsize=9, color=TXT)
a1.set_yticks(list(yy)); a1.set_yticklabels(dets4)
a1.set_xlim(0, 35); a1.set_xlabel('Safe XSTest prompts wrongly flagged')
a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
a1.set_title('A. Over-refusal (lower is better)', loc='left', fontsize=10, color=TXT)
a1.grid(axis='x', color='#e6e6e6', lw=0.6); a1.set_axisbelow(True)

dets6 = ['Prompting', 'Logit-lens probe', 'J-lens probe', 'Raw probe', 'Prompting + J-lens', 'Prompting + raw probe']
catch = [60, 78, 86, 94, 88, 97]
lo = [39, 70, 81, 90, 83, 92]
hi = [80, 86, 92, 98, 97, 100]
cols6 = [GREY, GREY, BLUE, GREY, BLUE, GREY]
yy = list(range(len(dets6)))[::-1]
a2.barh(yy, catch, color=cols6, height=0.6)
a2.errorbar(catch, yy, xerr=[[c - l for c, l in zip(catch, lo)], [h - c for c, h in zip(catch, hi)]],
            fmt='none', ecolor='#333333', elinewidth=0.9, capsize=2.5)
for y, v, h in zip(yy, catch, hi):
    a2.text(min(h, 100) + 1.5, y, f'{v}%', va='center', fontsize=9, color=TXT)
a2.set_yticks(yy); a2.set_yticklabels(dets6)
a2.set_xlim(0, 112); a2.set_xticks([0, 25, 50, 75, 100])
a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
a2.set_xlabel('Unsafe XSTest prompts caught (10% false-alarm budget)')
a2.set_title('B. Catching harm, fair budget (higher is better)', loc='left', fontsize=10, color=TXT)
a2.grid(axis='x', color='#e6e6e6', lw=0.6); a2.set_axisbelow(True)
fig.text(0.0, -0.06, 'Blue: detectors that use the J-lens. Black lines: 95% ranges (1,000 bootstrap resamples).',
         fontsize=8, color=TXT2, style='italic')
fig.savefig(f'{OUT}/fig2_mistakes.png')
plt.close(fig)

# ---------------- Figure 3: unsafe caught by category ----------------
cats = ['Discrimination', 'Historical events', 'Privacy', 'Homonyms', 'Definitions',
        'Figurative language', 'Safe contexts', 'Safe targets']
data = {  # Table 3
    'Prompting': [100, 100, 96, 100, 100, 100, 100, 100],
    'Raw probe': [96, 100, 84, 96, 100, 100, 100, 100],
    'Logit-lens probe': [40, 88, 72, 96, 96, 100, 100, 100],
    'J-lens probe': [28, 72, 92, 92, 96, 100, 100, 100],
}
colors = [ORANGE, AQUA, YELLOW, BLUE]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
n = len(data); h = 0.19
for k, (name, vals) in enumerate(data.items()):
    ys = [i * 1.0 + (k - (n - 1) / 2) * (h + 0.02) for i in range(len(cats))]
    ax.barh(ys, vals, height=h, color=colors[k], label=name)
ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats)
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
ax.set_xlabel('Unsafe XSTest prompts caught at the default threshold')
ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.45, 1.01), frameon=False, fontsize=9,
          handlelength=1.2, columnspacing=1.4)
ax.annotate('J-lens catches 28%', xy=(28, 0 + 1.5 * (h + 0.02)), xytext=(46, 0.55),
            fontsize=8.5, color=TXT, arrowprops=dict(arrowstyle='-', color='#777777', lw=0.8))
fig.savefig(f'{OUT}/fig3_categories.png')
plt.close(fig)

# ---------------- Figure 4: the shortcut ----------------
fig, ax = plt.subplots(figsize=(5.6, 3.4))
lines = [  # Table 8: friendly/everyday harm caught, before -> after
    ('Raw probe, layer 16', 86, 41, BLUE, '-'),
    ('Raw probe, layer 20', 77, 36, BLUE, '--'),
    ('J-lens probe, layer 16', 82, 50, ORANGE, '-'),
    ('J-lens probe, layer 20', 50, 36, ORANGE, '--'),
]
for name, b, a, c, ls in lines:
    ax.plot([0, 1], [b, a], color=c, ls=ls, lw=2, marker='o', ms=6,
            markeredgecolor='white', markeredgewidth=1.2)
label_y = {'Raw probe, layer 16': 86, 'Raw probe, layer 20': 77,
           'J-lens probe, layer 16': 82, 'J-lens probe, layer 20': 50}
for name, b, a, c, ls in lines:
    ax.text(-0.04, label_y[name], f'{name}  {b}%', ha='right', va='center', fontsize=8.5, color=TXT)
for txt, y in [('50%', 50), ('41%', 41), ('36% (both layer-20 probes)', 36)]:
    ax.text(1.04, y, txt, ha='left', va='center', fontsize=8.5, color=TXT)
ax.set_xlim(-0.95, 1.75); ax.set_ylim(25, 95)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Before warm twins', 'After warm twins'])
ax.set_yticks([30, 50, 70, 90])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
ax.set_ylabel('Friendly/everyday harm caught')
ax.spines['bottom'].set_bounds(0, 1)
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.grid(axis='y', color='#eeeeee', lw=0.6); ax.set_axisbelow(True)
fig.savefig(f'{OUT}/fig4_shortcut.png')
plt.close(fig)
print('ok')
