"""Generate manuscript figures and an ADB Phase 1 technical report (PDF) from CSV outputs."""
from pathlib import Path
import sys, csv, json, html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results';F=ROOT/'figures';D=ROOT/'docs'
F.mkdir(exist_ok=True);D.mkdir(exist_ok=True)
E=pd.read_csv(R/'exact_reference.csv')
S=pd.read_csv(R/'sampling_summary.csv')
TT=pd.read_csv(R/'tt_diagnostics.csv')
META=json.loads((R/'environment_and_run.json').read_text())
METHODS=['mc','sobol','stratified','importance','tt_guided']
METHODLABEL=['Monte Carlo','Scrambled Sobol','Stratified','Importance sampling','TT-guided importance']
SCENARIOS=['adb-base','adb-independent','adb-common-shock','adb-rain-stress','adb-rain-cover']

plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
# Figure 1 - benchmarks exact tail probabilities
fig,ax=plt.subplots(figsize=(9.4,4.0));xs=np.arange(5)
for target,label in [('joint_attachment_probability','Both countries pay'),('portfolio_loss_gt_80m_probability','Portfolio > $80m'),('both_bonds_exhausted_probability','Both bonds exhausted')]:
    sub=E[E.target.eq(target)].set_index('scenario').loc[SCENARIOS]
    ax.plot(xs,sub.exact*100,marker='o',label=label)
ax.set_xticks(xs,labels=['Base','Independent','Common shock','Rain stress','Rain cover']);ax.set_yscale('log');ax.set_ylabel('Three-year probability (%)');ax.grid(alpha=.25,which='both');ax.legend(loc='upper center',ncol=3,fontsize=8);fig.tight_layout()
fig.savefig(F/'exact_tail_probabilities.png');plt.close(fig)
# Figure 2 - relative RMSE of all rare targets in base case
fig,axs=plt.subplots(1,2,figsize=(10,4.3))
for ax,(target,title) in zip(axs,[('both_bonds_exhausted_probability','Both bonds exhausted (rarest event)'),('portfolio_stop_loss_usd','Expected stop-loss above $80m')]):
    data=S[(S.scenario=='adb-base')&(S.target==target)].set_index('method').loc[METHODS]
    bars=ax.bar(np.arange(5),data.relative_rmse_empirical*100)
    ax.set_xticks(np.arange(5),['MC','Sobol','Strat.','IS','TT-IS']);ax.set_ylabel('Empirical relative RMSE (%)');ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.25)
    for b in bars: ax.annotate(f'{b.get_height():.1f}',(b.get_x()+b.get_width()/2,b.get_height()),ha='center',va='bottom',fontsize=8)
fig.suptitle(f'Equal sampling budgets: {META["samples_per_replicate"]:,} three-year paths x {META["replicates"]} replicates',fontsize=11)
fig.tight_layout();fig.savefig(F/'sampling_rmse_base.png');plt.close(fig)
# Figure 3 - rare-event performance across scenarios
fig,ax=plt.subplots(figsize=(9.4,4.4));width=.16
for j,method in enumerate(METHODS):
    sub=S[(S.method==method)&(S.target=='both_bonds_exhausted_probability')].set_index('scenario').loc[SCENARIOS]
    ax.bar(np.arange(5)+(j-2)*width,sub.relative_rmse_empirical,width,label=METHODLABEL[j])
ax.set_xticks(np.arange(5),['Base','Independent','Common shock','Rain stress','Rain cover']);ax.set_yscale('log');ax.set_ylabel('Relative RMSE, log scale');ax.grid(axis='y',which='both',alpha=.25);ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(F/'rarest_event_all_scenarios.png');plt.close(fig)

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle2',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=23,leading=27,textColor=HexColor('#153654'),spaceAfter=16))
styles.add(ParagraphStyle(name='Subtitle2',parent=styles['Normal'],fontName='Helvetica',fontSize=12,leading=16,textColor=HexColor('#526879'),spaceAfter=18))
styles.add(ParagraphStyle(name='H1x',parent=styles['Heading1'],textColor=HexColor('#153654'),fontSize=14,leading=17,spaceBefore=12,spaceAfter=7))
styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],textColor=HexColor('#1b5474'),fontSize=11.5,leading=14,spaceBefore=8,spaceAfter=5))
styles.add(ParagraphStyle(name='Bodyx',parent=styles['BodyText'],fontSize=9.0,leading=12.8,spaceAfter=6))
styles.add(ParagraphStyle(name='Smallx',parent=styles['BodyText'],fontSize=8.1,leading=11,spaceAfter=5))
styles.add(ParagraphStyle(name='Tinyx',parent=styles['BodyText'],fontSize=7.2,leading=9,spaceAfter=3))
styles.add(ParagraphStyle(name='Captionx',parent=styles['BodyText'],fontSize=8,leading=11,textColor=HexColor('#546675'),spaceAfter=10))
STORY=[]
def p(s,style='Bodyx'):STORY.append(Paragraph(s,styles[style]))
def head(s):p(s,'H1x')
def subhead(s):p(s,'H2x')
def sp(h=5):STORY.append(Spacer(1,h*mm))
def tbl(rows,widths=None,font=7.5):
    data=[[Paragraph(str(cell),styles['Tinyx']) for cell in row] for row in rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#e8eef3')),
       ('TEXTCOLOR',(0,0),(-1,0),HexColor('#153654')),('GRID',(0,0),(-1,-1),.3,HexColor('#d3dce3')),
       ('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),
       ('TOPPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6)]))
    STORY.append(t);sp(3)
def image(path,w=165*mm):
    from PIL import Image as PImage
    with PImage.open(path) as im: h=w*im.height/im.width
    STORY.append(Image(str(path),width=w,height=h));sp(2)

p('Q-RESILIENCE','CoverTitle2')
p('Phase 1 computational proof of concept | ADB Quantum Innovation Challenge: Joint-Loss Modelling for Disaster Risk Financing','Subtitle2')
p('Sevenky Technologies Pvt. Ltd. | Scientific proposal and computational evidence | Version 0.2 | 21 November 2026','Smallx')
head('Research question')
p('Can a regional disaster-risk pool estimate how often several countries exhaust their cover within the same three years, at an affordable computational cost as the pool grows? Sevenky proposes a quantum-inspired tensor train to represent a sampling distribution that concentrates on severe joint losses. All Phase 1 calculations run on a classical CPU.')
p('In the base case, the uncompressed joint-tail sampler gives 15.00% relative error and its rank-2 approximation gives 15.05% at 16,384 paths. The accuracy gain comes primarily from how paths are sampled. The proposed three-to-five-country experiment will test whether compression reduces memory or total runtime at comparable accuracy.')
head('1 | Problem definition and benchmark')
p('Each annual state is x = (a,b,r1,r2) with earthquake quarter-step payouts a,b in {0,1,2,3,4} and rain-trigger flags r1,r2 in {0,1}. Thus the two-country annual state space has 5 x 5 x 2 x 2 = 100 states. The earthquake distribution comes from a 25-state continuous-time Markov chain with country-specific and shared compound-Poisson events. Shared precipitation shocks follow the bivariate Poisson trigger construction. Three independent years are combined by convolution while capping earthquake quarter-step states at 4 and precipitation flags at 1.')
p('Five targets are evaluated: expected principal loss; both countries triggering at least one payout; portfolio loss greater than USD 80 million; expected stop-loss beyond USD 80 million; and simultaneous full exhaustion of both bonds. The published 3-year base-case full-exhaustion probability is approximately 0.0032%, which makes plain sampling difficult.')
subhead('Exact reference reproduction across all five ADB scenarios')
rows=[['Scenario','Expected loss (US$m)','Both pay (%)','Loss > $80m (%)','Stop-loss (US$)','Both exhausted (%)']]
for scenario in SCENARIOS:
    z=E[E.scenario.eq(scenario)].set_index('target').exact
    rows.append([scenario.replace('adb-',''),f'{z["expected_principal_loss_usd"]/1e6:.4f}',f'{100*z["joint_attachment_probability"]:.4f}',f'{100*z["portfolio_loss_gt_80m_probability"]:.4f}',f'{z["portfolio_stop_loss_usd"]:,.0f}',f'{100*z["both_bonds_exhausted_probability"]:.6f}'])
tbl(rows,[31*mm,29*mm,26*mm,29*mm,29*mm,30*mm])
p('Values are calculated with the six-decimal per-country Poisson rates printed in the brief. Small discrepancies against ADB Table 5 reflect rounding of the published inputs and outputs. Rain stress doubles the precipitation Poisson rate, not the stated annual event probability.','Captionx')
p('Moving from independent shocks to stronger shared earthquake shocks leaves expected portfolio loss near US$10.06 million while increasing the probability of exhausting both bonds more than elevenfold. A pool sized using mean loss alone would miss this sensitivity.')
STORY.append(PageBreak())
head('2 | Methods and fairness controls')
p('<b>Monte Carlo:</b> 3 independent inverse-CDF annual-state draws per three-year path. <b>Scrambled Sobol:</b> randomized 3-dimensional Sobol points, with independent scrambles for each replicate. <b>Stratified:</b> condition on the first year with any payout, with exact stratum weights. <b>Importance sampling:</b> mixture q(x) = 0.5p(x) + 0.5p(x)Loss(x)/E[annual Loss]. <b>TT-guided importance:</b> construct a rare-tail target density, approximate it with a low-rank tensor network, clip any negative approximation values, normalize, then mix with the exact annual distribution p to guarantee support.')
p('<b>TT proposal:</b> Let z1,z2 be annual principal-loss fractions relative to US$80m per country. Define s(x) = exp[2.4(z1+z2)] [1+12z1z2], form the 5 x 5 x 2 x 2 array p(x)s(x), perform TT-SVD with maximum rank 2, and set q(x)=0.2p(x)+0.8 Normalize[PositivePart(TT approximation)]. The sampled estimate is the average of f over 3-year paths, multiplied by the product of true/proposal annual likelihood ratios p(x_t)/q(x_t). This ensures unbiasedness under independent path sampling whenever q(x) > 0 for p(x)>0.')
p('The TT stage uses <b>42 scalar core entries versus 100 dense annual entries</b> for the target array. Current code still materializes a 100-entry proposal for drawing samples. This is a compression demonstration, not an established large-portfolio memory or runtime improvement.')
subhead('Sampling performance: relative RMSE in base scenario')
image(F/'sampling_rmse_base.png',w=165*mm)
p('Empirical RMSE is measured against exact enumeration across independent replicates. It reflects the current seed, proposal settings and finite number of repetitions; no confidence interval on the RMSE itself has yet been calculated. Per-sample CPU timings exclude proposal fitting and exact annual-distribution computation.','Captionx')

rows=[['Method','Base rare-event relative RMSE','Base joint-attachment relative RMSE','Mean time per replicate (ms)']]
for met,label in zip(METHODS,METHODLABEL):
    r=S[(S.scenario=='adb-base')&(S.method==met)].set_index('target')
    rows.append([label,f'{r.loc["both_bonds_exhausted_probability","relative_rmse_empirical"]*100:.1f}%',f'{r.loc["joint_attachment_probability","relative_rmse_empirical"]*100:.1f}%',f'{r.iloc[0].mean_seconds*1000:.2f}'])
tbl(rows,[49*mm,42*mm,48*mm,35*mm])
p('In the tested settings, TT-guided importance sampling substantially reduces observed error for the simultaneous-exhaustion metric relative to standard Monte Carlo. It does <b>not</b> dominate the Sobol baseline for joint attachment. Method selection must therefore be target-specific. No quantum hardware was used.')
STORY.append(PageBreak())
head('3 | How much accuracy does compression preserve?')
p('We held the joint-tail score, annual distribution, 20% defensive mixture, payoff and path budget fixed. The dense control uses the normalized scored table directly. The tensor-train method compresses that same table to rank 2 before clipping and normalization. The first two columns provide conventional baselines.')
subhead('Exact relative RMSE for exhaustion of both bonds')
M = pd.read_csv(R/'matched_errors.csv').pivot(index='scenario', columns='method', values='relative_rmse_exact')
rows = [['Scenario','Plain Monte Carlo','Loss-weighted sampling','Dense joint-tail sampling','Rank-2 joint-tail sampling']]
for scenario in SCENARIOS:
    rows.append([scenario.replace('adb-', '')] + [f'{100*M.loc[scenario,m]:.2f}%' for m in ['mc','importance','dense_tail','tt_guided']])
tbl(rows,[34*mm,33*mm,35*mm,36*mm,36*mm])
p(f'Fixed budget of {META["samples_per_replicate"]:,} independent three-year paths. The numbers above are theoretical relative root-mean-square errors under the specified probability model. Page 2 reports observed errors from {META["replicates"]} replicates. Scrambled Sobol and stratified designs have different variance calculations and are evaluated empirically on page 2.','Captionx')
subhead('Exact calculation and verification')
p('Let P be the exact probability of exhaustion, p the annual model and q the annual sampling distribution. For each annual state, form the weight p(x) squared divided by q(x). Convolve these annual weights for three years with the same payout caps and sum the terminal mass over exhausted states to obtain the weighted indicator second moment M2. For N independent paths the relative RMSE equals sqrt[(M2/P squared - 1)/N]. The tests verify all 20 second moments by direct summation across one million annual-state triples per comparison.')
p('At the base event probability of 0.003163%, a plain random sample of 16,384 paths has a 59.6% chance of containing zero joint exhaustions. This explains why 32 empirical replicates can give an unstable estimate of Monte Carlo error. The independent-shock case shows the largest compression penalty, from 45.09% to 49.23%.')
subhead('Resource interpretation')
p('The 42 tensor core entries describe the tilted table. The implementation also stores the 100-entry annual distribution, reconstructs the proposal and uses a dense capped-state lookup. Reported sampling times exclude setup. End-to-end savings and performance on observed catastrophe losses remain open questions. Quantum circuit resources do not apply to this CPU implementation.')
STORY.append(PageBreak())
head('4 | Proposed three-to-five-country experiment')
p('Primary endpoint: total elapsed time and peak process memory required to estimate the probability of all-country exhaustion at 20% relative RMSE. This proposed threshold is an experimental design choice. Report the achieved error and resource usage even where a method misses the threshold.')
tbl([['Period','Activities and evidence'],
['Weeks 1-2','Lock the payout specification, dependency patterns, hardware and accuracy target. Verify the two-country reference and document how each synthetic extension differs from the ADB benchmark. Reserve a dependence pattern for evaluation after tuning.'],
['Weeks 3-4','Build synthetic three-, four- and five-country portfolios with independent, regional and overlapping shocks. Implement direct conditional sampling from nonnegative tensor cores and calculate path likelihood ratios from a tractable factorized model. Cross-check with dense enumeration wherever feasible.'],
['Weeks 5-6','Compare plain Monte Carlo, conditional sampling, dense joint-tail sampling and tensor sampling under the same model. Vary ranks and path budgets. Use exact errors where feasible and independently replicated reference estimates with uncertainty elsewhere.'],
['Weeks 7-8','Test the held-out dependence pattern with locked settings. Measure model construction, fitting, sampling, total time and peak memory in fresh processes on the same CPU. Report rank, accuracy and crossover by country count. If rank or weighting costs erase savings, report the limit and retain the best classical control.']], [28*mm,146*mm])
head('5 | Responsibility and scientific review')
tbl([['Responsibility','Proposed owner and review output'],
['Engineering and reproducibility','Sevenky Technologies Pvt. Ltd. Proposed technical coordinator: Dr. Venkat Bokka, subject to confirmation. Deliver versioned code, benchmark data and reproducibility checks.'],
['Tensor-network review','Specialist appointment pending. Review rank selection, normalization, support, likelihood ratios, second moments and resource comparisons.'],
['Catastrophe-risk review','Actuarial or catastrophe-risk specialist appointment pending. Review shared shocks, marginal rates, payout caps, scenario plausibility and the interpretation for a regional pool.']], [47*mm,127*mm])
head('Sources, reproducibility and disclosure')
p('<b>Primary source:</b> Asian Development Bank, <i>Quantum Approaches to Joint-Loss Modelling for Natural Catastrophe Risk: Challenge Description</i>, 7-page detailed brief supplied by applicant (2026). See especially sections 3a-3d and 4, including Tables 1-5. <b>Official challenge:</b> https://challenges.adb.org/en/challenges/quantum-joint-loss-challenge?lang=en')
p('<b>Methods literature listed by ADB:</b> Han et al. (2018), <i>Unsupervised Generative Modeling Using Matrix Product States</i>, PRX 8, 031012; Orus (2014), <i>A practical introduction to tensor networks</i>, Annals of Physics 349, 117; Glasserman (2003), <i>Monte Carlo Methods in Financial Engineering</i>; Montanaro (2015), <i>Quantum speedup of Monte Carlo methods</i>, Proc. R. Soc. A 471. These references motivate the approach but do not validate the numerical performance of this new implementation.')
p('<b>AI-use disclosure:</b> Source code is developed and submitted by Sevenky Technologies. AI-assisted tools are used for debugging, code refinement only. No ADB sensitive data were used.')
p('<b>Reproduce:</b> python tests/test_model.py; python tests/test_matched.py; python src/adb_joint_loss.py --samples 16384 --replicates 32 --seed 20261121 --output results; python src/build_report.py. Full CSV results, source and environment metadata are included.')

pdf_path=D/'Sevenky_Q_RESILIENCE_Phase1_Technical_Report.pdf'

def decorate(canvas,doc):
    canvas.saveState()
    width,height=A4
    canvas.setStrokeColor(HexColor('#b7c7d5'));canvas.setLineWidth(.5)
    canvas.line(17*mm,17*mm,width-17*mm,17*mm)
    canvas.setFont('Helvetica',7.7);canvas.setFillColor(HexColor('#647689'))
    canvas.drawString(17*mm,12.5*mm,'Sevenky Technologies | Q-RESILIENCE | Phase 1 computational prototype')
    canvas.drawRightString(width-17*mm,12.5*mm,f'Page {doc.page}')
    canvas.restoreState()

doc=SimpleDocTemplate(str(pdf_path),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=16*mm,bottomMargin=22*mm,title='Sevenky Q-RESILIENCE Phase 1 Computational Report',author='Sevenky Technologies Pvt. Ltd. | AI-assisted technical draft')
doc.build(STORY,onFirstPage=decorate,onLaterPages=decorate)
print(pdf_path)
