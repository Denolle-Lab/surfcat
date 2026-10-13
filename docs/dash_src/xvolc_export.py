"""Dashboard section #xvolc (Marine 12 Oct): Rainier-only vs volcano-balanced, Rainier-matched aug -> xvolc_section.html."""
import glob
import os
import pandas as pd

R = os.path.expanduser('~/surfcat')
H = os.path.dirname(os.path.abspath(__file__))
O = f'{R}/data/qc/xvolc'
s = pd.read_csv(f'{O}/summary.csv')
s['grp'] = s.run.str.split('_').str[0]
W = pd.read_csv(f'{O}/windows.csv.gz')

# Rainier augmented test recall at matched Rainier false-pick rate (descriptive: threshold read off test, not used for selection)
CAPS = (1.5, 2.0, 2.5)
m = []
for fn in sorted(glob.glob(f'{O}/scores_*.csv.gz')):
    run = os.path.basename(fn)[7:-7]
    t = pd.read_csv(fn).merge(W, left_on='w', right_index=True)
    t = t[(t.split == 'test') & (t.cond == 'aug') & (t.volcano == 'Mt_Rainier')]
    c = t.groupby('thr')[['negative', 'hit', 'fp']].apply(lambda g: pd.Series(dict(rec=g[~g.negative].hit.mean(), fp=g.fp.sum() / (len(g) * 120 / 3600))))
    m.append(dict(run=run, **{f'm{cap}': c[c.fp <= cap].rec.max() for cap in CAPS}))
s = s.merge(pd.DataFrame(m), on='run')

GRP = [('r3', 'Rainier only', 'v3'), ('r4', 'Rainier only', 'v4'), ('a3', 'all, balanced', 'v3'), ('a4', 'all, balanced', 'v4'),
       ('v3c', 'all, old aug', 'v3'), ('v4c', 'all, old aug', 'v4')]
COLS = ['dev_recall', 'Mt_Rainier_aug_recall', 'Mt_Rainier_clean_recall', 'm2.0', 'Mt_Hood_aug_recall',
        'Mt_St_Helens_aug_recall', 'Newberry_aug_recall', 'Mt_Rainier_aug_fp_h', 'Mt_Rainier_aug_eq_picked']
g = s.groupby('grp')
mu, sd, n = g[COLS].mean(), g[COLS].std(), g.size()
best = {c: mu.loc[['r3', 'r4', 'a3', 'a4'], c].idxmax() for c in COLS[:7]}


def cell(k, c):
    v, e = mu.loc[k, c], sd.loc[k, c]
    if c == 'Mt_Rainier_aug_fp_h':
        txt = f'{v:.1f} ± {e:.1f}'
    elif c == 'Mt_Rainier_aug_eq_picked':
        txt = f'{v*100:.0f}% ± {e*100:.0f}'
    else:
        txt = f'{v:.3f} ± {e:.3f}'
    return f'<td class="r num">{"<b>" + txt + "</b>" if best.get(c) == k else txt}</td>'


rows = ''.join(f'<tr><td>{lab}</td><td>{rec}</td><td class="r num">{n[k]}</td>{"".join(cell(k, c) for c in COLS)}</tr>' for k, lab, rec in GRP)
mrows = ''.join(f'<tr><td>{lab} · {rec}</td>' + ''.join(f'<td class="r num">{mu_:.3f} ± {sd_:.3f}</td>' for mu_, sd_ in
                [(s[s.grp == k][f'm{cap}'].mean(), s[s.grp == k][f'm{cap}'].std()) for cap in CAPS]) + '</tr>' for k, lab, rec in GRP)
r = lambda k, c: mu.loc[k, c]
html = f'''<!-- ===================== 13 OCT: RAINIER-ONLY VS BALANCED ===================== -->
<section id="xvolc">
  <div class="head"><div class="eyebrow">18 · Latest · 13 Oct</div><h2>Training on all volcanoes (balanced) matches Rainier-only on Rainier and generalizes better elsewhere</h2>
  <p class="muted">Marine (12 Oct): dev should have the same distribution as train, augmentation should be designed for the target (Mt Rainier), and we should build several models (Rainier-only and all volcanoes evenly balanced) and compare them across volcanoes. New Rainier-matched augmentation (<code>config/su_picker_augment_rainier.yaml</code>: second su event 2%, earthquake overlay 5%, earthquake swap 10%, real noise at 8–30 dB, resampling 5%, horizontals zeroed 10%; augmented windows with SNR &lt; 10 dB drop from 17.7% to 6.6%, Rainier's own clips are 3.7%). 12 runs from scratch: v3 and v4 × Rainier-only (3,058 train traces) or balanced (Rainier, St Helens, Newberry one third each) × seeds 0–2, all with augmented dev for checkpoint and threshold selection. Reference: the cleaned v3/v4 from section 16 (old augmentation, 2 seeds).</p></div>
  <p class="note"><b style="color:var(--fg)">How it is scored.</b> Same window scheme as section 17 (120 s windows scored alone), but with the Rainier augmentation, 3 augmented windows per test trace, each paired with its clean window. Threshold per model on augmented dev at ≤ 3 false picks/h: Rainier dev for the Rainier-only models, mean of Rainier, St Helens and Newberry dev for the rest. Hood has no train or dev data, so it is a fully unseen volcano for every model.</p>
  <div class="keys">
    <div class="key"><div class="v num">{r("a4","Mt_Rainier_aug_recall"):.3f}<small>a4</small></div><div class="l">Rainier augmented test recall, balanced v4, 3-seed mean. Rainier-only v4 {r("r4","Mt_Rainier_aug_recall"):.3f}, v3 {r("r3","Mt_Rainier_aug_recall"):.3f}. At a matched 2 false picks/h on Rainier test: {r("a4","m2.0"):.3f} vs {r("r4","m2.0"):.3f} / {r("r3","m2.0"):.3f}, a tie.</div></div>
    <div class="key"><div class="v num">+{(r("a4","Mt_Hood_aug_recall")-r("r4","Mt_Hood_aug_recall"))*100:.0f}<small>pts Hood</small></div><div class="l">Balanced over Rainier-only (v4) on the unseen volcano, Mt Hood: {r("a4","Mt_Hood_aug_recall"):.3f} vs {r("r4","Mt_Hood_aug_recall"):.3f}. St Helens +{(r("a4","Mt_St_Helens_aug_recall")-r("r4","Mt_St_Helens_aug_recall"))*100:.0f}, Newberry +{(r("a4","Newberry_aug_recall")-r("r4","Newberry_aug_recall"))*100:.0f}.</div></div>
    <div class="key"><div class="v num">{r("a3","Mt_Rainier_aug_eq_picked")*100:.0f}% / {r("a4","Mt_Rainier_aug_eq_picked")*100:.0f}%</div><div class="l">Rainier earthquake-swap windows that get a pick, balanced v3 / v4. The v3 vs v4 trade-off from section 17 is still there.</div></div>
  </div>
  <div class="card tw"><table><thead><tr><th>Trained on</th><th>Recipe</th><th class="r">Seeds</th><th class="r">Aug dev recall</th><th class="r">Rainier aug</th><th class="r">Rainier clean</th><th class="r">Rainier aug @ 2 FP/h</th><th class="r">Hood aug (unseen)</th><th class="r">St Helens aug</th><th class="r">Newberry aug</th><th class="r">Rainier FP/h</th><th class="r">Rainier eq picked</th></tr></thead><tbody>{rows}</tbody></table>
  <p class="muted tiny" style="margin-top:8px">Mean ± sd over seeds; bold = best of the four new recipes. Recall over windows with the target onset; FP/h = picks more than 2 s from every labelled su arrival, per window-hour, on Rainier augmented test at the dev threshold. "@ 2 FP/h" reads the threshold off Rainier test so every model has at most 2 false picks/h; it is a check, not a selection rule. Rainier test is 2023+ only: 595 traces, 1,426 augmented onset windows.</p></div>
  <div class="card tw"><h3 style="margin-bottom:8px">Rainier augmented recall at matched false picks</h3><table><thead><tr><th>Model</th><th class="r">≤ 1.5 FP/h</th><th class="r">≤ 2 FP/h</th><th class="r">≤ 2.5 FP/h</th></tr></thead><tbody>{mrows}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">At the dev threshold, balanced v4 runs at {r("a4","Mt_Rainier_aug_fp_h"):.1f} false picks/h on Rainier test versus 2.3–2.6 for the others, so part of its higher raw Rainier recall is a looser operating point. At matched false picks all four new recipes are within ~3 points; all beat the old-augmentation v4.</p></div>
  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>Rainier-only training buys nothing on Rainier.</b> <span class="muted">At matched false picks, Rainier-only and balanced models are within seed noise on Rainier test, so the extra St Helens and Newberry data does not dilute the target.</span></div></li>
    <li><span class="pill ok">answer</span><div><b>Balanced training generalizes; Rainier-only does not.</b> <span class="muted">Rainier-only v3 drops to {r("r3","Mt_St_Helens_aug_recall"):.2f} on St Helens and {r("r3","Mt_Hood_aug_recall"):.2f} on Hood; balanced v4 keeps {r("a4","Mt_St_Helens_aug_recall"):.2f} and {r("a4","Mt_Hood_aug_recall"):.2f}. Balanced v4 has the highest recall on every volcano (on Rainier only at its looser operating point).</span></div></li>
    <li><span class="pill wip">small gain</span><div><b>Rainier-matched augmentation + augmented dev helps a little.</b> <span class="muted">Balanced v4 vs old-augmentation v4 (same data, different augmentation and dev): Rainier {r("v4c","Mt_Rainier_aug_recall"):.3f} → {r("a4","Mt_Rainier_aug_recall"):.3f}, Hood {r("v4c","Mt_Hood_aug_recall"):.3f} → {r("a4","Mt_Hood_aug_recall"):.3f}; for v3 there is no gain (balanced v3 vs old v3: Rainier {r("v3c","Mt_Rainier_aug_recall"):.3f} → {r("a3","Mt_Rainier_aug_recall"):.3f}, Hood {r("v3c","Mt_Hood_aug_recall"):.3f} → {r("a3","Mt_Hood_aug_recall"):.3f}). The old reference has only 2 seeds and a wide spread.</span></div></li>
    <li><span class="pill wip">trade-off</span><div><b>v3 still makes fewer earthquake picks.</b> <span class="muted">Balanced v3 picks {r("a3","Mt_Rainier_aug_eq_picked")*100:.0f}% of Rainier earthquake windows and has lower false picks, at {(r("a4","Mt_Rainier_aug_recall")-r("a3","Mt_Rainier_aug_recall"))*100:.0f} points less Rainier recall. Which matters more depends on how the picks are used downstream.</span></div></li>
  </ul>
</section>
'''
open(f'{H}/xvolc_section.html', 'w').write(html)
print(mu.round(3).T.to_string())
