"""Create a standalone Vietnamese HTML report and scientific plots from artifacts."""
import sys,json,base64,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from src.evaluation import metrics

RES=ROOT/'results';PLOTS=RES/'plots';PLOTS.mkdir(exist_ok=True)
LABELS={'dummy_majority':'Majority','always_vulnerable':'Always vulnerable','word_lr':'Token LR','char_svm':'Character SVM','complement_nb':'Complement NB','structural_trees':'Extra Trees','textcnn':'TextCNN','multiview_v1':'DT074 V1','fused_lr':'DT074 feature fusion','multiview_v2':'DT074 V2'}
ORDER=list(LABELS)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})

def image_tag(name):return '<img alt="'+html.escape(name)+'" src="data:image/png;base64,'+base64.b64encode((PLOTS/name).read_bytes()).decode()+'">'
def table_html(df,**kw):return df.to_html(index=False,border=0,classes='data',escape=True,**kw)

def main():
    files=list(RES.glob('*/seed*/metrics.csv'))
    if not files:raise RuntimeError('No completed experiments')
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);df.to_csv(RES/'all_metrics.csv',index=False)
    core_rows=len(df)
    sanity=[]
    for f in sorted(RES.glob('*/seed*/predictions.csv.gz')):
        pr=pd.read_csv(f);pr=pr[pr.model=='multiview_v2'];m=metrics(pr.label,np.ones(len(pr)),.5)
        m.update(dataset=f.parent.parent.name,seed=int(f.parent.name[4:]),model='always_vulnerable',inference_seconds=0.,train_search_seconds=0.)
        sanity.append(m)
    pd.DataFrame(sanity).to_csv(RES/'sanity_baselines.csv',index=False)
    df=pd.concat([df,pd.DataFrame(sanity)],ignore_index=True);df.to_csv(RES/'all_metrics_with_sanity.csv',index=False)
    manifest=json.loads((ROOT/'data/processed/manifest.json').read_text(encoding='utf8'))
    datasets=[x for x in ['juliet','owasp','devign'] if x in set(df.dataset)]
    summary=df.groupby(['dataset','model']).agg(f1_mean=('f1','mean'),f1_std=('f1','std'),precision_mean=('precision','mean'),recall_mean=('recall','mean'),pr_auc_mean=('pr_auc','mean'),fpr_mean=('false_positive_rate','mean'),n_runs=('seed','count')).reset_index();summary.to_csv(RES/'summary.csv',index=False)
    fig,axs=plt.subplots(1,len(datasets),figsize=(6*len(datasets),5.2),squeeze=False)
    for ax,d in zip(axs[0],datasets):
        a=summary[summary.dataset==d].set_index('model').reindex(ORDER);ys=np.arange(len(a));colors=['#087f8c' if m=='multiview_v2' else '#426b99' if m.startswith('multiview') or m=='fused_lr' else '#a8b7c7' for m in a.index]
        ax.barh(ys,a.f1_mean,xerr=a.f1_std.fillna(0),color=colors,capsize=3);ax.set_yticks(ys,[LABELS[x] for x in a.index]);ax.invert_yaxis();ax.set_xlim(0,1.04);ax.set_xlabel('Vulnerability-class F1');ax.set_title(d.upper());ax.grid(axis='x',alpha=.2)
    fig.suptitle('Within-dataset comparison: mean and SD over three grouped splits');fig.tight_layout();fig.savefig(PLOTS/'model_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)
    # Precision-recall from one declared seed, without pooling overlapping seed test sets.
    fig,axs=plt.subplots(1,len(datasets),figsize=(6*len(datasets),4.8),squeeze=False)
    for ax,d in zip(axs[0],datasets):
        pred=pd.read_csv(RES/d/'seed42/predictions.csv.gz')
        for model in ['word_lr','char_svm','textcnn','multiview_v1','multiview_v2']:
            a=pred[pred.model==model];precision,recall,_=precision_recall_curve(a.label,a.score);ax.plot(recall,precision,label=LABELS[model],lw=2 if model=='multiview_v2' else 1)
        ax.set(xlabel='Recall',ylabel='Precision',title=d.upper(),xlim=(0,1),ylim=(0,1.03));ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Precision-recall curves on seed 42 held-out test');fig.tight_layout();fig.savefig(PLOTS/'precision_recall.png',dpi=170,bbox_inches='tight');plt.close(fig)
    # Training dynamics for the same declared reference split.
    fig,axs=plt.subplots(1,len(datasets),figsize=(6*len(datasets),4.5),squeeze=False)
    budgets=[]
    for ax,d in zip(axs[0],datasets):
        history=json.loads((RES/d/'seed42/validation_search.json').read_text())
        curve=[r for r in history if r['model']=='textcnn']
        ax.plot([r['epoch'] for r in curve],[r['validation_f1'] for r in curve],marker='o',color='#087f8c');ax.set(xlabel='Epoch',ylabel='Validation F1',title=d.upper(),ylim=(0,1.03));ax.grid(alpha=.2)
    fig.suptitle('TextCNN model selection uses validation only');fig.tight_layout();fig.savefig(PLOTS/'training_curves.png',dpi=170,bbox_inches='tight');plt.close(fig)
    for f in sorted(RES.glob('*/seed*/validation_search.json')):
        hist=json.loads(f.read_text())
        for model in sorted({r['model'] for r in hist}):
            selected=[r for r in hist if r['model']==model]
            budgets.append({'dataset':f.parent.parent.name,'seed':int(f.parent.name[4:]),'model':model,'configurations_or_epochs':len(selected),'best_validation_f1':max(r['validation_f1'] for r in selected)})
    pd.DataFrame(budgets).to_csv(RES/'search_budget.csv',index=False)
    error_rows=[]
    for f in sorted(RES.glob('*/seed*/predictions.csv.gz')):
        pr=pd.read_csv(f);pr=pr[(pr.model=='multiview_v2')&(pr.prediction!=pr.label)].copy()
        pr['error_type']=np.where(pr.label==1,'false_negative','false_positive')
        error_rows.append(pr)
    errors=pd.concat(error_rows,ignore_index=True);errors.to_csv(RES/'error_analysis.csv.gz',index=False,compression='gzip')
    error_summary=errors.groupby(['dataset','cwe','error_type']).size().reset_index(name='error_occurrences_across_splits');error_summary.to_csv(RES/'error_summary.csv',index=False)
    worst=error_summary.sort_values('error_occurrences_across_splits',ascending=False).head(20)
    comparisons=[]
    for f in sorted(RES.glob('*/seed*/paired_comparison.json')):
        d=json.loads(f.read_text());d.update(dataset=f.parent.parent.name,seed=int(f.parent.name[4:]));comparisons.append(d)
    comp=pd.DataFrame(comparisons);comp.to_csv(RES/'paired_comparisons.csv',index=False)
    n_clear_positive=int((comp.group_bootstrap_ci95_low>0).sum())
    n_clear_negative=int((comp.group_bootstrap_ci95_high<0).sum())
    uncertainty=f'Trong {len(comp)} phép so sánh theo seed, có {n_clear_positive} khoảng bootstrap 95% hoàn toàn dương và {n_clear_negative} khoảng hoàn toàn âm. Chưa có bằng chứng V2 vượt baseline ổn định; các khoảng này chưa hiệu chỉnh cho nhiều phép so sánh.'
    robust_files=[f.parent/'robustness_validated.csv' if (f.parent/'robustness_validated.csv').exists() else f for f in RES.glob('*/seed*/robustness.csv')]
    robust=pd.concat([pd.read_csv(f) for f in robust_files],ignore_index=True);robust.to_csv(RES/'robustness_all.csv',index=False)
    cross_path=RES/'cross_dataset_metrics.csv';cross=pd.read_csv(cross_path) if cross_path.exists() else pd.DataFrame()
    if not cross.empty:
        cross['target_always_vulnerable_f1']=2*cross.positives/(cross.n+cross.positives)
        cross['f1_minus_constant_positive']=cross.f1-cross.target_always_vulnerable_f1
        cross.to_csv(RES/'cross_dataset_with_sanity.csv',index=False)
    op_path=RES/'operating_points.csv';ops=pd.read_csv(op_path) if op_path.exists() else pd.DataFrame()
    opdisplay=ops[['dataset','seed','target_validation_fpr','observed_validation_fpr','validation_recall','threshold','precision','recall','f1','false_positive_rate']] if not ops.empty else ops
    if not cross.empty:
        matrix=cross.groupby(['source','target']).f1.mean().unstack().reindex(index=datasets,columns=datasets)
        for d in datasets:matrix.loc[d,d]=summary[(summary.dataset==d)&(summary.model=='multiview_v2')].f1_mean.iloc[0]
        fig,ax=plt.subplots(figsize=(7.3,5.5));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu');ax.set_xticks(range(len(datasets)),datasets);ax.set_yticks(range(len(datasets)),datasets);ax.set_xlabel('Test dataset');ax.set_ylabel('Train dataset')
        for i in range(len(datasets)):
            for j in range(len(datasets)):ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',color='white' if matrix.iloc[i,j]>.65 else '#102a43',fontsize=18)
        ax.set_title('DT074 V2 F1: frozen source threshold\nDiagonal: within-dataset; off-diagonal: transfer');fig.colorbar(im,ax=ax,label='F1');fig.tight_layout();fig.savefig(PLOTS/'cross_dataset.png',dpi=170,bbox_inches='tight');plt.close(fig)
    counts=pd.DataFrame([{'Dataset':d,'Đơn vị sau lọc':manifest['datasets'][d]['samples'],'Nhóm':manifest['datasets'][d]['groups'],'Dương':manifest['datasets'][d]['class_counts']['1'],'Âm':manifest['datasets'][d]['class_counts']['0'],'Hàng trùng/mâu thuẫn đã bỏ':manifest['datasets'][d]['duplicate_or_conflicting_rows_removed']} for d in datasets])
    display=summary.copy();display['model']=display.model.map(LABELS)
    for c in display.columns:
        if c.endswith(('_mean','_std')):display[c]=display[c].map(lambda x:f'{x:.4f}')
    conclusions=[]
    for d in datasets:
        a=summary[summary.dataset==d].set_index('model');own=a.loc['multiview_v2'];base=a.loc[[m for m in ['dummy_majority','always_vulnerable','word_lr','char_svm','complement_nb','structural_trees','textcnn'] if m in a.index]].sort_values('f1_mean',ascending=False).iloc[0]
        diff=own.f1_mean-base.f1_mean
        conclusions.append(f'{d}: V2 F1 trung bình {own.f1_mean:.4f}; baseline có F1 test trung bình cao nhất là {LABELS[base.name]} ({base.f1_mean:.4f}). Chênh lệch mô tả {diff:+.4f}. Đây là tóm tắt sau đánh giá, không phải tiêu chí chọn model.')
    complete=core_rows==81 and len(cross)==18
    status='Đã hoàn tất ma trận chính' if complete else 'Kết quả đang cập nhật, chưa đủ toàn bộ ma trận'
    content=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>DT074 — Kết quả thực nghiệm cuối kỳ</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1250px;margin:40px auto;padding:0 24px;color:#102a43;background:#f8fafc}}h1{{font-size:34px}}h2{{margin-top:44px}}img{{max-width:100%;height:auto;background:white}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}th,td{{padding:9px 12px;border-bottom:1px solid #d6e0e9;text-align:left}}th{{background:#102a43;color:white}}.scroll{{overflow:auto}}.note{{border-left:4px solid #087f8c;padding-left:18px}}code{{background:#e8eef4;padding:2px 5px}}a{{color:#087f8c}}</style>
<h1>Phát hiện lỗ hổng mã nguồn bằng DT074-MultiView</h1><p><strong>Phần cuối kỳ, tách biệt với báo cáo giữa kỳ</strong></p><p>{status}. Có {core_rows} kết quả model/dataset/seed của ma trận chính, thêm {len(sanity)} đối chứng luôn dự đoán có lỗ hổng và {len(cross)} phép chuyển dataset. Các số dưới đây tính từ artifact chạy thật.</p>
<p class="note"><strong>Kết luận hiện tại:</strong> {html.escape(uncertainty)} Điểm trung bình trong cùng nguồn dữ liệu và kết quả chuyển miền phải đọc riêng.</p>
<p class="note">Bài báo Assal et al. là nghiên cứu phỏng vấn. Đây là phần mở rộng kỹ thuật về source-code classification. Không có bằng chứng để gọi là tái lập thuật toán bài báo gốc hay cải thiện động lực lập trình viên.</p>
<h2>Dữ liệu và phép chia</h2>{table_html(counts)}<p>Ba seed 42, 123, 2026; train/validation/test xấp xỉ 60/20/20. Tách theo họ nguồn/commit và template. Tất cả model trên một dataset/seed dùng đúng cùng split. Số nhóm và mã/template không giao nhau giữa các phần. Các seed có thể có test giao nhau, nên không phải ba mẫu thí nghiệm độc lập.</p>
<p>Juliet dùng phương thức Java; OWASP dùng file Java kèm helper; Devign dùng hàm C/C++. Devign được chia lại theo nhóm, vì vậy không trực tiếp so với điểm official split CodeXGLUE. Không đánh đồng các dataset thành cùng độ khó.</p>
<h2>Mô hình và quá trình cải tiến</h2><p>Baseline: majority, token TF-IDF + Logistic Regression, character TF-IDF + Linear SVM, Complement NB, Extra Trees và TextCNN embedding ngẫu nhiên. V1 kết hợp token và đặc trưng bảo mật. V2 thêm ký tự, RBF và lựa chọn convex fusion trên validation. Đặc trưng bảo mật là heuristic từ vựng, không phải AST/taint analysis.</p><p>Mỗi model tuyến tính/NB/cây thử ba cấu hình. TextCNN chọn tối đa năm epoch. V2 có ngân sách tìm kiếm fusion lớn hơn từng baseline. Cấu hình, epoch và ngưỡng được lưu trong frozen_selection.json trước khi chấm test. Không train lại vì điểm test thấp. CodeBERT và Devign GNN thuộc phần tài liệu, chưa được chạy trong ma trận.</p>
<h2>So sánh trên cùng tập test</h2>{image_tag('model_comparison.png')}<ul>{''.join('<li>'+html.escape(t)+'</li>' for t in conclusions)}</ul><p>F1 ở đây là F1 lớp lỗ hổng, không phải macro-F1. Thanh lỗi là độ lệch chuẩn qua các cách chia, không phải khoảng tin cậy. Always vulnerable là đối chứng cố định đo riêng từ cùng nhãn test, không train hoặc tune; recall và FPR đều bằng 1. Mô hình có F1 gần đối chứng này chưa chứng minh học được cách phân biệt hai lớp.</p><div class="scroll">{table_html(display)}</div>
<h2>Quá trình huấn luyện TextCNN</h2>{image_tag('training_curves.png')}<p>Embedding train từ đầu. Epoch tốt nhất được chọn theo validation, không theo test. Đây là baseline thích nghi từ kiến trúc TextCNN, không phải tái lập điểm bài báo gốc.</p>
<h2>Đường precision–recall</h2>{image_tag('precision_recall.png')}<p>Dùng seed 42 để tránh gộp mẫu lặp từ các seed. PR-AUC là average precision; prevalence ảnh hưởng mạnh đến cách so sánh giữa dataset.</p>
<h2>Độ chắc chắn của khác biệt</h2><p>Baseline tham chiếu chọn bằng F1 validation. Bootstrap theo nhóm với 400 lần lấy mẫu cho chênh lệch F1 V2 − baseline. Khoảng chứa 0 chưa chứng minh V2 tốt hơn ổn định. McNemar chỉ là chỉ số bổ sung do giả định độc lập từng mẫu.</p><div class="scroll">{table_html(comp.round(5))}</div>
<h2>Ngưỡng để giảm báo nhầm</h2><p>Phân tích bổ sung sau khi thấy FPR cao ở thực nghiệm chính, không phải kiểm chứng xác nhận độc lập. Giữ nguyên model, chọn ngưỡng có recall validation cao nhất trong giới hạn FPR 5%, 10% hoặc 20%, rồi chấm test. Ngưỡng không dùng nhãn test để chọn; giới hạn FPR trên validation không bảo đảm FPR trên test. Không ghi đè ngưỡng tối ưu F1 ban đầu.</p><div class="scroll">{table_html(opdisplay.round(5)) if not ops.empty else 'Đang chạy.'}</div>
<h2>Cùng mô hình, khác dataset</h2>{image_tag('cross_dataset.png') if not cross.empty else '<p>Chưa hoàn tất.</p>'}<p>Ngoài đường chéo: huấn luyện ở nguồn và giữ nguyên ngưỡng nguồn khi chấm test đích. Loại trùng hash/template với train/validation nguồn. Chuyển Java/C thay đổi cả ngôn ngữ, miền và đơn vị mẫu, nên điểm thấp không tự chứng minh một thành phần riêng bị lỗi. Bảng thêm F1 đối chứng luôn dự đoán dương trên chính tập đích và chênh lệch với đối chứng này; điểm F1 chuyển miền cao có thể chỉ do dự đoán gần như tất cả là dương.</p><div class="scroll">{table_html(cross.round(5)) if not cross.empty else ''}</div>
<h2>Robustness</h2><p>Đổi khoảng trắng rồi chuẩn hóa như train, hoặc đổi tên biến cục bộ theo heuristic. Không điều chỉnh model. Biến đổi tên chưa kiểm chứng biên dịch tương đương nên chỉ dùng để stress test.</p><div class="scroll">{table_html(robust[['dataset','seed','perturbation','f1','prediction_agreement']].round(5))}</div>
<h2>Phân tích lỗi còn lại</h2><p>Bảng dưới đếm số lần sai qua ba split, có thể chứa cùng mẫu ở nhiều seed. Devign không có CWE tương ứng trong bản dữ liệu dùng nên ghi unknown. Đây là mô tả lỗi sau đánh giá, chưa dùng để sửa model hoặc chọn lại ngưỡng.</p><div class="scroll">{table_html(worst)}</div><p><a href="error_analysis.csv.gz">Dự đoán sai từng mẫu</a> · <a href="error_summary.csv">Tổng hợp lỗi theo CWE</a></p>
<h2>Giới hạn và bước tiếp theo</h2><ul><li>Dữ liệu tổng hợp có thể chứa cấu trúc dễ học và near-duplicate chưa phát hiện.</li><li>Chưa benchmark CodeBERT hoặc Devign GNN trên cùng split; chưa thể kết luận vượt các model này.</li><li>V1–V2 thay đổi nhiều thành phần cùng lúc; cần thêm ablation từng nhánh để quy kết đóng góp.</li><li>Threshold chọn trên validation tối ưu F1, chưa phải ngưỡng triển khai rủi ro thực tế. Điểm SVM qua sigmoid chưa phải xác suất hiệu chỉnh.</li><li>Muốn vòng phát triển tiếp theo cần tập kiểm chứng chưa dùng, không chọn lại theo test đã xem.</li><li>Không so F1 trên dataset mới với 50% trên 8 unit giữa kỳ để khẳng định cải thiện trực tiếp.</li></ul>
<h2>Nguồn và tái lập</h2><p><a href="../docs/RELATED_WORK.md">Tổng hợp bài báo và dataset</a> · <a href="../docs/PROTOCOL.md">Giao thức</a> · <a href="../README.md">Lệnh chạy</a> · <a href="all_metrics.csv">Metrics chi tiết</a> · <a href="../data/processed/manifest.json">Provenance và chia dữ liệu</a></p><p>Nguồn chính: <a href="https://samate.nist.gov/SARD/test-suites/111">NIST Juliet</a>, <a href="https://github.com/OWASP-Benchmark/BenchmarkJava">OWASP BenchmarkJava</a>, <a href="https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection">Devign/CodeXGLUE</a>, <a href="https://arxiv.org/abs/2403.18624">PrimeVul</a>, <a href="https://arxiv.org/abs/1408.5882">TextCNN</a>.</p></html>'''
    (RES/'report.html').write_text(content,encoding='utf8')
    md=['# Kết quả thực nghiệm cuối kỳ','',status+'.',f'Có {len(df)} kết quả model/dataset/seed (gồm {len(sanity)} đối chứng cố định) và {len(cross)} phép chuyển dataset.','',uncertainty,'',*conclusions,'','Các kết luận trên là mô tả test đã chạy; xem khoảng tin cậy theo nhóm trước khi khẳng định tốt hơn.','', 'Báo cáo đầy đủ: [report.html](../results/report.html). Bảng số: [summary.csv](../results/summary.csv).','', 'Không có kết luận vượt CodeBERT, Devign GNN hoặc tái lập toàn bộ bài báo Assal et al.']
    (ROOT/'docs/RESULTS.md').write_text('\n'.join(md),encoding='utf8')
    print('REPORT_READY',RES/'report.html',flush=True)

if __name__=='__main__':main()
