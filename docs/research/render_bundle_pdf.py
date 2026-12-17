from pathlib import Path
import re,html,json
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether
from docx import Document
from docx.shared import Pt
P=Path(r'D:\AI-Projects\SpecDecode-Lab\output\research-bundle-20261128')
pdfmetrics.registerFont(TTFont('Song',r'C:\Windows\Fonts\simsun.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('Hei',r'C:\Windows\Fonts\simhei.ttf'))
pdfmetrics.registerFontFamily('Song',normal='Song',bold='Hei',italic='Song',boldItalic='Hei')
styles={
 'body':ParagraphStyle('body',fontName='Song',fontSize=10.3,leading=16.2,spaceAfter=7,wordWrap='CJK'),
 'h1':ParagraphStyle('h1',fontName='Hei',fontSize=19,leading=27,spaceAfter=18),
 'h2':ParagraphStyle('h2',fontName='Hei',fontSize=13,leading=20,spaceBefore=15,spaceAfter=8,keepWithNext=True),
 'h3':ParagraphStyle('h3',fontName='Hei',fontSize=11.5,leading=18,spaceBefore=10,spaceAfter=6,keepWithNext=True),
 'caption':ParagraphStyle('caption',fontName='Song',fontSize=9,leading=14,spaceAfter=12,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='Song',fontSize=9,leading=14,wordWrap='CJK')}
def inline(s):
 s=html.escape(s)
 s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:'<link href="'+m[2]+'" color="#285f7c">'+m[1]+'</link>' if m[2].startswith('http') else m[1],s)
 s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
 return s.replace('`','')
def footer(c,d):
 c.saveState();c.setFont('Song',8);c.setFillColor(colors.HexColor('#667078'))
 c.drawString(43,24,'科研材料整合 · 2026-11-28 · 已完成结果与研究计划分列')
 c.drawRightString(A4[0]-43,24,str(d.page));c.restoreState()
def render(name):
 if name=='给中介老师的详细科研报告':
  styles['body'].leading=15.6
  styles['body'].spaceAfter=6
 source=(P/(name+'.md')).read_text(encoding='utf-8');lines=source.splitlines();story=[];docx=Document();style=docx.styles['Normal'];style.font.name='宋体';style.font.size=Pt(10.5)
 i=0
 while i<len(lines):
  line=lines[i].strip();i+=1
  if not line:continue
  if line.startswith('!['):
   rel=re.search(r'\((.+)\)',line).group(1);im=Image(str(P/rel));w=509;h=im.imageHeight*w/im.imageWidth;im.drawWidth=w;im.drawHeight=h
   story.append(im);docx.add_picture(str(P/rel),width=__import__('docx').shared.Inches(6));continue
  if line.startswith('|'):
   group=[line]
   while i<len(lines) and lines[i].strip().startswith('|'):group.append(lines[i].strip());i+=1
   group=[x for x in group if not re.match(r'^\|[\s:|\-]+\|$',x)]
   vals=[[c.strip() for c in x.strip('|').split('|')] for x in group];n=max(map(len,vals));widths=[509/n]*n
   table=Table([[Paragraph(inline(c),styles['cell']) for c in row] for row in vals],colWidths=widths,repeatRows=1,hAlign='LEFT')
   table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f0f4')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#526d7b')),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#aebbc2')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([table,Spacer(1,10)])
   dt=docx.add_table(rows=0,cols=n);dt.style='Table Grid'
   for row in vals:
    cells=dt.add_row().cells
    for cell,text in zip(cells,row):cell.text=text
   continue
  level=len(line)-len(line.lstrip('#'))
  if level:
   text=line[level:].strip();key='h1' if level==1 else 'h2' if level==2 else 'h3';story.append(Paragraph(inline(text),styles[key]));docx.add_heading(text,level=min(level,3));continue
  key='caption' if re.match(r'^[图表]\d',line) else 'body'
  story.append(Paragraph(inline(line),styles[key]));docx.add_paragraph(re.sub(r'\*\*|`','',line))
 target=P/(name+'.pdf');SimpleDocTemplate(str(target),pagesize=A4,rightMargin=43,leftMargin=43,topMargin=42,bottomMargin=43,title=name,author='Research working manuscript').build(story,onFirstPage=footer,onLaterPages=footer)
 docx.save(P/(name+'.docx'));print(target)
for name in ['研究论文整合稿','给中介老师的详细科研报告']:render(name)
