#write tables as word docs so they can be pasted straight into the paper
#Marion Carr

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


#set every border of a cell, rules on the sides given and explicitly none elsewhere
#(leaving left and right unset makes word draw notches where the rules meet)
def cell_borders(cell, ruled):
    borders = OxmlElement('w:tcBorders')
    for side in ['top', 'left', 'bottom', 'right']:
        edge = OxmlElement(f'w:{side}')
        if side in ruled:
            edge.set(qn('w:val'), 'single')
            edge.set(qn('w:sz'), '8')
            edge.set(qn('w:color'), '000000')
        else:
            edge.set(qn('w:val'), 'nil')
        borders.append(edge)
    cell._tc.get_or_add_tcPr().append(borders)


#one table in its own doc: caption above, bold header, booktabs style rules
#every cell is a list of lines, widths are in inches, center puts everything but the first column in the middle
def save_table(path, title, caption, header, rows, widths, center=True):
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Cambria'
    style.font.size = Pt(10)

    cap = doc.add_paragraph()
    cap.add_run(title + ' ').bold = True
    cap.add_run(caption)

    table = doc.add_table(rows=len(rows) + 1, cols=len(header))
    table.autofit = False
    for col, width in zip(table._tbl.tblGrid.findall(qn('w:gridCol')), widths):
        col.set(qn('w:w'), str(int(Inches(width).twips)))

    last = len(rows)
    for i, row in enumerate([header] + rows):
        for j, lines in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.width = Inches(widths[j])
            cell_borders(cell, ['top', 'bottom'] if i == 0 else ['bottom'] if i == last else [])

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            if center and j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for n, line in enumerate(lines):
                run = p.add_run(line)
                run.bold = i == 0
                if n < len(lines) - 1:
                    run.add_break()

    doc.save(path)
