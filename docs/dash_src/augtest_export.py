"""Dashboard section #augtest (Marine 12 Oct item 1): augmented sealed test -> augtest_section.html."""
import os
import pandas as pd

R = os.path.expanduser('~/surfcat')
H = os.path.dirname(os.path.abspath(__file__))
s = pd.read_csv(f'{R}/data/qc/aug_test/summary.csv').set_index('run')
t = pd.read_csv(f'{R}/data/qc/aug_test/windows.csv.gz')
t['augs'] = t.augs.fillna('')
PAIRS = [('v4 · seed 0', 'v4_scratch_eqclass_gaussian', 'v4c_s0'), ('v4 · seed 1', 'v4s_s1', 'v4c_s1'),
         ('v3 · seed 0', 'v3_scratch_eqpeak01_gaussian', 'v3c_s0'), ('v3 · seed 1', 'v3s_s1', 'v3c_s1')]
f = lambda v: f'{v:.3f}'
rows = []
for lab, old, new in PAIRS:
    for run, data in [(old, 'old'), (new, 'cleaned')]:
        r = s.loc[run]
        rows.append(f'<tr><td>{lab}</td><td>{data}</td><td class="r num">{r.thr:g}</td>'
                    f'<td class="r num">{f(r.recall_clean)} [{f(r.recall_clean_lo)}–{f(r.recall_clean_hi)}]</td>'
                    f'<td class="r num"><b>{f(r.recall_aug)}</b> [{f(r.recall_aug_lo)}–{f(r.recall_aug_hi)}]</td>'
                    f'<td class="r num">{r.recall_drop*100:.1f}</td><td class="r num">{f(r.recall_aug_2023)}</td>'
                    f'<td class="r num">{f(r.recall_aug_hood)}</td><td class="r num">{r.fp_h_clean:.1f} → {r.fp_h_aug:.1f}</td>'
                    f'<td class="r num">{r.eq_neg_picked*100:.0f}%</td></tr>')
on = t[~t.negative].copy()
on['core'] = on.augs.str.split('|').apply(lambda a: [x for x in a if x and x != 'polarity_flip'])
one = on[on.core.str.len() <= 1].copy()
one['core'] = one.core.apply(lambda a: a[0] if a else 'none')
one['core'] = one.core.str.replace(r'bandwidth_\d+', 'bandwidth', regex=True)
b = one.groupby('core').agg(n=('hit_aug', 'size'), aug=('hit_aug', 'mean'), clean=('hit_clean', 'mean'))
b['n'] = (b.n / t.run.nunique()).round().astype(int)
NAMES = {'none': 'none (gain / polarity only)', 'real_noise': 'real noise (SNR −5 to 20 dB)', 'eq_overlay': 'earthquake overlay',
         'stack': 'second su event stacked', 'component_dropout': 'horizontals zeroed', 'gap': 'data gaps', 'bandwidth': '50 / 40 Hz resampling'}
b = b.assign(drop=b.clean - b.aug).sort_values('drop', ascending=False)
srows = ''.join(f'<tr><td>{NAMES.get(k, k)}</td><td class="r num">{int(r.n)}</td><td class="r num">{f(r.clean)}</td>'
                f'<td class="r num">{f(r.aug)}</td><td class="r num">{r["drop"]*100:.1f}</td></tr>' for k, r in b.iterrows())
rn = one[one.core == 'real_noise'].copy()
rn['bin'] = pd.cut(rn.snr_target, [-5, 0, 5, 10, 15, 20])
rb = rn.groupby('bin', observed=True).agg(aug=('hit_aug', 'mean'), clean=('hit_clean', 'mean'))
nrows = ''.join(f'<tr><td>{int(k.left)} to {int(k.right)} dB</td><td class="r num">{f(r.clean)}</td><td class="r num">{f(r.aug)}</td></tr>' for k, r in rb.iterrows())
mean = lambda runs, c: s.loc[runs, c].mean()
v4o, v4c, v3o, v3c = [mean(r, 'recall_aug') for r in (['v4_scratch_eqclass_gaussian', 'v4s_s1'], ['v4c_s0', 'v4c_s1'],
                                                        ['v3_scratch_eqpeak01_gaussian', 'v3s_s1'], ['v3c_s0', 'v3c_s1'])]
nw = int(s.n_windows.iloc[0])
html = f'''<!-- ===================== 12 OCT: AUGMENTED TEST ===================== -->
<section id="augtest">
  <div class="head"><div class="eyebrow">17 · Latest · 12 Oct</div><h2>The test set with training augmentation: every model loses about 23 points, the ranking does not change</h2>
  <p class="muted">Marine asked (12 Oct) that test data get the same augmentation as training, so models are compared under the same perturbations. Each of the 1,321 cleaned test traces went through the full training pipeline three times (random 120 s onset window, second su event, earthquake overlay or swap, real noise, 50/40 Hz resampling, horizontals zeroed, gaps, polarity and gain), giving {nw:,} windows. No training waveform is used: stacked su events and noise come from other test clips, earthquakes from the earthquake bank's dev split. Each window is drawn once with a fixed seed, and all nine models score the identical window. Each augmented window is paired with the clean window at the same start in the same clip.</p></div>
  <p class="note"><b style="color:var(--fg)">Not the clip numbers.</b> Windows are scored one at a time (no sliding/stitching), with the onset anywhere from 2 s to 118 s into the window, so even the clean recall here (0.72–0.80) is below the clip-level recall in section 16 (0.79–0.84). Read the paired difference, not the absolute values. Thresholds are each model's clean dev threshold from section 16; 3-class models use the E veto 0.5.</p>
  <div class="keys">
    <div class="key"><div class="v num">−22 to −24<small>points</small></div><div class="l">Recall drop from clean to augmented windows, every model. The 95% CIs on the drop (±2 points) overlap for all nine.</div></div>
    <div class="key"><div class="v num">{v4o:.2f} / {v4c:.2f}</div><div class="l">v4 two-seed mean recall on augmented test: trained on old / cleaned data. v3: {v3o:.2f} / {v3c:.2f}. Cleaning still makes no difference.</div></div>
    <div class="key"><div class="v num">5–6%<small>v3</small></div><div class="l">Earthquake-only windows (eq swap) that get a pick: v3 5–6%, v4 11–20%. Same order as on the dev earthquake bank.</div></div>
  </div>
  <div class="card tw"><table><thead><tr><th>Model</th><th>Trained on</th><th class="r">Thr</th><th class="r">Clean windows [95% CI]</th><th class="r">Augmented [95% CI]</th><th class="r">Drop (pts)</th><th class="r">Aug 2023+</th><th class="r">Aug Hood &lt;2023</th><th class="r">False picks /h</th><th class="r">Eq windows picked</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
  <p class="muted tiny" style="margin-top:8px">Recall over windows that contain the target onset; CIs bootstrap over events. False picks /h: picks more than 2 s from every labelled su arrival (picks on an overlaid earthquake count), per hour of window, clean → augmented. Locked v4 (fine-tuned from v2): clean {f(s.loc["v4_eqclass_gaussian"].recall_clean)}, augmented {f(s.loc["v4_eqclass_gaussian"].recall_aug)}.</p></div>
  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">Which augmentation costs the recall</h3><table><thead><tr><th>Only this block fired</th><th class="r">Windows</th><th class="r">Clean</th><th class="r">Augmented</th><th class="r">Drop</th></tr></thead><tbody>{srows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Windows where exactly one block changed the window (polarity/gain ignored), mean over the nine models; window counts per model. "none" matching exactly is the check that the pairing works.</p></div>
    <div class="card tw"><h3 style="margin-bottom:8px">Real noise, by target SNR</h3><table><thead><tr><th>Target SNR</th><th class="r">Clean</th><th class="r">Augmented</th></tr></thead><tbody>{nrows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Real-noise-only windows, all models. The target is the SNR of the first 5 s after the onset (2–10 Hz excess power), which is small for emergent onsets, so even 10–20 dB is a large noise increase for a clip that was at 30 dB. Misses are missing picks, not late picks: on the onset P falls from about 0.63 to about 0.28.</p></div>
  </div>
  <ul class="find">
    <li><span class="pill ok">same answer</span><div><b>The augmented test does not change any conclusion.</b> <span class="muted">All models drop by the same 22–24 points; cleaned vs old data is still a tie; seed spread (3–5 points) is still larger than any recipe difference in recall.</span></div></li>
    <li><span class="pill wip">trade-off</span><div><b>v4 keeps slightly more recall, v3 makes far fewer earthquake picks.</b> <span class="muted">Two-seed means on augmented windows: v4 {(v4o+v4c)/2:.2f}, v3 {(v3o+v3c)/2:.2f}; earthquake-swap windows picked: v4 11–20%, v3 5–6%; false picks/h on augmented windows v3 0.9–1.3 vs v4 1.4–2.2.</span></div></li>
    <li><span class="pill no">hardest</span><div><b>Buried onsets and overlaid earthquakes are where recall goes.</b> <span class="muted">Real noise alone costs ~58 points, an earthquake overlay ~42 and a second stacked su event ~27; resampling, gaps and dropped horizontals cost 0–2. This is the same split the training loss showed on 7 Oct (item 1): the gap is EqOverlay and low SNR.</span></div></li>
  </ul>
</section>
'''
open(f'{H}/augtest_section.html', 'w').write(html)
print(b.round(3)); print(rb.round(3)); print(v4o, v4c, v3o, v3c)
