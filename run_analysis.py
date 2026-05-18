# -*- coding: utf-8 -*-
"""Auto-extracted from bias_variance_analysis.ipynb"""
import json, sys, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')  # non-interactive backend, saves PNG without display

with open('bias_variance_analysis.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
script = '\n\n# ── CELL SEPARATOR ──\n\n'.join(
    (c['source'] if isinstance(c['source'], str) else ''.join(c['source']))
    for c in code_cells
)

# patch plt.show() to no-op since we use Agg backend
script = script.replace('plt.show()', '# plt.show()  [disabled: using Agg backend]')

exec(compile(script, 'bias_variance_analysis.ipynb', 'exec'), {'__name__': '__main__'})
