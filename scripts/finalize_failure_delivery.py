"""Artifact integrity index for a stopped pilot; never declares independent approval."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
qa=R/'evidence/verification/report-pdf-qa/qa.json';q=json.loads(qa.read_text())
for row in q:
    row['visual_review']='Root and A inspected all final PDFium contact-sheet pages: no clipping, overlap, replacement glyphs or unreadable figure; Chinese font renders correctly. Poppler also rendered all pages; fallback display-font warnings retained, no missing-glyph issue observed in PDFium.'
    row['visual_review_date']='2026-11-30 Asia/Shanghai'
qa.write_text(json.dumps(q,indent=2),encoding='utf-8')
freeze=R/'evidence/freezes/pilot-20261129T155707527008Z/manifest.json'
h=hashlib.sha256()
for p in sorted((R/'src/specdecode_lab').glob('*.py')):h.update(p.name.encode()+p.read_bytes())
assert h.hexdigest()=='d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908'
paths=[R/p for p in ['README.md','STATUS.md','requirements-lock.txt','data/manifest.json','docs/conclusion-ledger.md','docs/author-response-v3.md','docs/learning-and-contributions.md','docs/application/consultant-update-draft.md','evidence/runtime/gpu-budget.json','evidence/runtime/model-verification.json','evidence/verification/pilot-mismatch-20261129T160409386910Z/result.json','evidence/verification/pilot-mismatch-20261129T160409386910Z/position42-logits.pt','evidence/verification/report-pdf-qa/qa.json']]
for folder,glob in [('docs/manuscript','*.md'),('output/pdf','specdecode-engineering-case-study-*.pdf'),('results/pilot-v35-calibration-01','*'),('results/pilot-v35-observation-01','*'),('results/pilot-v35-analysis-01','*'),('results/pilot-v35-failure-report','*'),('evidence/freezes/pilot-20261129T155707527008Z','*'),('docs/reviews/v3','*.md'),('docs/research/v3-evidence','*.md')]:paths.extend((R/folder).glob(glob))
paths.extend(R/p for p in ['AGENTS.md','scripts/build_case_report.py','scripts/inspect_report_pdf.py','scripts/diagnose_pilot_mismatch.py','scripts/write_failure_delivery.py','scripts/finalize_failure_delivery.py'])
unique=sorted(set(p for p in paths if p.is_file()))
manifest={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'stopped exploratory pilot; no performance approval','production_code_hash_unchanged':h.hexdigest(),'calibration_requests':16,'observation_recorded_requests':5,'unrun_planned_observation_requests':75,'correctness_failed_blocks':1,'unassessed_user_learning':True,'files':[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in unique]}
p=R/'evidence/delivery-manifest-20261130.json';p.write_text(json.dumps(manifest,indent=2))
text='''# 最终证据入口（停止档位）

- 当前结论：STATUS.md；docs/conclusion-ledger.md。
- 环境/模型/依赖：requirements-lock.txt；evidence/runtime/model-verification.json；evidence/freezes/pilot-20261129T155707527008Z。
- 原始校准16行：results/pilot-v35-calibration-01/runs.jsonl；policy.json；metadata.json；serialization.json。
- 观察失败5行：results/pilot-v35-observation-01/runs.jsonl；failure.json；failure-status.json。75次未运行，不是失败样本也不是成功样本。
- 严格分析失败审计：results/pilot-v35-analysis-01/run-audit.json；没有性能summary/图。
- 同前缀logits诊断：evidence/verification/pilot-mismatch-20261129T160409386910Z/result.json及position42-logits.pt。
- 唯一报告图为数值诊断图，不是性能图：results/pilot-v35-failure-report/figure-1-logit-diagnostic.png。
- 中英文原稿：docs/manuscript/engineering-case-study-en.md、engineering-case-study-zh.md；PDF在output/pdf。
- PDF逐页渲染/抽取/核验：evidence/verification/report-pdf-qa；EN5页/ZH4页。
- 中介草稿（未发送）：docs/application/consultant-update-draft.md；本人学习：docs/learning-and-contributions.md。
- A作者回应：docs/author-response-v3.md；B资料：docs/research/v3-evidence；C独立报告：docs/reviews/v3。
- 哈希清单：evidence/delivery-manifest-20261130.json。此清单证明指定文件身份，不代替独立审查通过。

正式性能研究未完成，旧pilot永不续写。修复需声明已暴露第一观察来源、新协议、新冻结、新审查。全部费用为本机已有资源，没有启动云收费、发布或发送材料。
'''
(R/'docs/delivery-index.md').write_text(text,encoding='utf-8');print(json.dumps({'indexed_files':len(unique),'code_hash':h.hexdigest(),'gpu_budget_seconds_used':sum(x['seconds'] for x in json.loads((R/'evidence/runtime/gpu-budget.json').read_text()))}))
