from pathlib import Path
import json,hashlib
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];out=R/'evidence/verification/report-pdf-qa';out.mkdir(parents=True,exist_ok=True)
report=[]
for path in sorted((R/'output/pdf').glob('specdecode-engineering-case-study-*.pdf')):
    doc=pdfium.PdfDocument(str(path));reader=PdfReader(path);images=[];pages=[]
    for i,page in enumerate(doc):
        image=page.render(scale=1.4).to_pil();p=out/f'{path.stem}-page-{i+1}.png';image.save(p)
        text=reader.pages[i].extract_text();(out/f'{path.stem}-page-{i+1}.txt').write_text(text,encoding='utf-8')
        pages.append({'page':i+1,'characters':len(text),'tail':text[-160:],'replacement_characters':text.count('\ufffd'),'png':str(p.relative_to(R))})
        image.thumbnail((410,580));images.append(image)
    sheet=Image.new('RGB',(820,620*((len(images)+1)//2)),'#e7edf1');draw=ImageDraw.Draw(sheet)
    for i,image in enumerate(images):x=(i%2)*410;y=(i//2)*620;sheet.paste(image,(x,y));draw.text((x+12,y+585),f'Page {i+1}',fill='black')
    sheet.save(out/f'{path.stem}-contact.png')
    report.append({'pdf':str(path.relative_to(R)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'page_count':len(doc),'pages':pages,'visual_review':'pending image inspection'})
(out/'qa.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps([{'pdf':r['pdf'],'pages':r['page_count'],'characters':[p['characters'] for p in r['pages']]} for r in report]))
