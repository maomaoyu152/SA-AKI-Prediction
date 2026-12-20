"""Editable clinical tables. The default grid reproduces 表1 of the reference manuscript."""
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt,Twips
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
def el(parent,key,**kwargs):
    t=parent.find(qn('w:'+key))
    if t is None:
        t=OxmlElement('w:'+key)
        parent.append(t)
    for k,v in kwargs.items():
        t.set(qn('w:'+k),str(v))
    return t
def font(x,size=9,bold=False):
    x.font.name='Times New Roman'
    x.font.size=Pt(size)
    x.font.bold=bold
    el(x._element.get_or_add_rPr(),'rFonts',eastAsia='宋体',ascii='Times New Roman',hAnsi='Times New Roman')
def put(p,s,center,size=9,bold=False):
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    f=p.paragraph_format
    f.space_before=f.space_after=Pt(0)
    f.line_spacing=1.5
    f.widow_control=False
    f.keep_together=True
    font(p.add_run(str(s)),size,bold)
def document():
    d=Document()
    d.core_properties.author=''
    d.core_properties.last_modified_by=''
    d.core_properties.comments=''
    sec=d.sections[0]
    sec.page_width,sec.page_height=Twips(11906),Twips(16838)
    sec.left_margin=sec.right_margin=Twips(1800)
    sec.top_margin=sec.bottom_margin=Twips(1440)
    sec.header_distance,sec.footer_distance=Twips(851),Twips(992)
    font(d.styles['Normal'])
    el(sec._sectPr,'docGrid',type='none')
    return d
def add_table(doc,zh_title,en_title,heads,rows,note,widths=None,newpage=False):
    widths=widths or [2310,1730,1730,1730,806]
    assert sum(widths)==8306 and len(heads)==len(widths)
    if zh_title:
        p=doc.add_paragraph()
        put(p,zh_title,True,12,True)
        p.paragraph_format.keep_with_next=True
        p.paragraph_format.page_break_before=newpage
    if en_title:
        p=doc.add_paragraph()
        put(p,en_title,True,10,True)
        p.paragraph_format.keep_with_next=True
    tbl=doc.add_table(rows=0,cols=len(widths))
    tbl.autofit=False
    tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    tp=tbl._tbl.tblPr
    el(tp,'tblW',w=8306,type='dxa')
    mar=el(tp,'tblCellMar')
    for edge,n in [('left',36),('right',36),('top',24),('bottom',24)]:
        el(mar,edge,w=n,type='dxa')
    for c,w in zip(tbl.columns,widths):
        c.width=Twips(w)
    data=[heads,*rows]
    for r,values in enumerate(data):
        assert len(widths)==len(values),values
        row=tbl.add_row()
        rp=row._tr.get_or_add_trPr()
        el(rp,'cantSplit')
        if not r:
            el(rp,'tblHeader')
        for j,(c,w,v) in enumerate(zip(row.cells,widths,values)):
            c.width=Twips(w)
            b=el(c._tc.get_or_add_tcPr(),'tcBorders')
            for e in ['top','bottom','left','right']:
                thick=(e=='top' and not r) or (e=='bottom' and r==len(data)-1)
                sz=12 if thick else 6 if e=='bottom' and not r else 0
                el(b,e,val='single' if sz else 'nil',sz=sz,space=0,color='000000')
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=c.paragraphs[0]
            put(p,v,j>0 or not r,bold=not r)
            if not r or (note and r==len(data)-1) or (r and all(x=='' for x in values[1:])):
                p.paragraph_format.keep_with_next=True
    if note:
        put(doc.add_paragraph(),note,False)
    return tbl
