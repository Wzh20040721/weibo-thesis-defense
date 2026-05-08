#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete LaTeX thesis to Word document converter
Converts 毕业论文_final.tex to Word document
Format specifications from 经管类专业范文模板整理.md

Usage: python latex_to_word.py
"""

import re
import os
import sys
from docx import Document
from docx.shared import Pt, Cm, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn, nsmap
from docx.oxml import OxmlElement

# =============================================================================
# FORMAT CONSTANTS (from 经管类专业范文模板整理.md)
# =============================================================================

# Page: A4, margins: top 30mm, bottom 25mm, left 30mm, right 25mm
PAGE_WIDTH = Cm(21)
PAGE_HEIGHT = Cm(29.7)
MARGIN_TOP = Cm(3)
MARGIN_BOTTOM = Cm(2.5)
MARGIN_LEFT = Cm(3)
MARGIN_RIGHT = Cm(2.5)

# Header: 小五号宋体, page number: 五号Times New Roman
HEADER_FONT_SIZE = Pt(9)
PAGE_NUM_FONT_SIZE = Pt(10.5)

# Font sizes:
# 三号=16pt (chapter titles, bold, center)
# 四号=14pt (section titles, bold)
# 小四=12pt (subsection titles, body text)
# 五号=10.5pt (references, normal text)
# 小五=9pt (captions, notes)

FONT_SIZES = {
    'three': 16,    # 三号 - chapter headings
    'four': 14,     # 四号 - section headings
    'small_four': 12,  # 小四 - subsection headings, body
    'five': 10.5,   # 五号 - references
    'small_five': 9, # 小五 - captions
}

# Line spacing: 1.25x for body text
LINE_SPACING = 1.25

# First line indent: 2 Chinese characters = 24pt
FIRST_LINE_INDENT = Pt(24)


class LaTeXToWordConverter:
    """Convert LaTeX thesis to properly formatted Word document"""

    def __init__(self, tex_file, output_file):
        self.tex_file = tex_file
        self.output_file = output_file
        self.doc = Document()
        self.current_pos = 0
        self.in_abstract = False
        self.footnotes = []

        # Unicode LaTeX escape sequences mapping
        self.unicode_map = {
            'ux6458ux8981': '摘要',
            'ux7eeaux8bba': '绪论',
            'ux6587ux732eux7efcux8ff0': '文献综述',
            'ux6570ux636eux6784ux5efaux4e0eux7279ux5f81ux5de5ux7a0b': '数据构建与特征工程',
            'ux5b9eux9a8cux8bbeux8ba1ux4e0eux7ed3ux679cux5206ux6790': '实验设计与结果分析',
            'ux7ed3ux8bbaux4e0eux5c55ux671b': '结论与展望',
            'ux7814ux7a76ux80ccux666f': '研究背景',
            'ux7814ux7a76ux610fux4e49': '研究意义',
            'ux6280ux672fux8defux7ebf': '技术路线',
            'ux4e3bux8981ux521bux65b0ux70b9': '主要创新点',
            'ux8bbaux6587ux7ed3ux6784ux5b89ux6392': '论文结构安排',
            'ux793eux4ea4ux5a92ux4f53ux5173ux6ce8ux5ea6ux9884ux6d4bux7814ux7a76': '社交媒体关注度预测研究',
            'ux6587ux672cux5185ux5bb9ux7279ux5f81ux4e0eux4f20ux64adux6548ux679c': '文本内容特征与传播效果',
            'ux60c5ux611fux7279ux5f81ux4e0eux65f6ux95f4ux7279ux5f81': '情感特征与时间特征',
            'ux673aux5668ux5b66ux4e60ux6a21ux578bux4e0eux53efux89e3ux91caux6027ux7814ux7a76': '机器学习模型与可解释性研究',
            'ux6587ux732eux8bc4ux8ff0': '文献评述',
            'ux6570ux636eux6765ux6e90ux4e0eux6837ux672cux6784ux5efa': '数据来源与样本构建',
            'ux5173ux6ce8ux5ea6ux6807ux7b7eux6784ux5efa': '关注度标签构建',
            'ux6587ux672cux9884ux5904ux7406': '文本预处理',
            'ux7279ux5f81ux5de5ux7a0b': '特征工程',
            'ux6a21ux578bux4e0eux7279ux5f81ux7ec4ux5408ux8bbeux8ba1': '模型与特征组合设计',
            'ux672cux7ae0ux5c0fux7ed3': '本章小结',
        }

    def _setup_page(self):
        """Setup page margins and size"""
        section = self.doc.sections[0]
        section.page_width = PAGE_WIDTH
        section.page_height = PAGE_HEIGHT
        section.top_margin = MARGIN_TOP
        section.bottom_margin = MARGIN_BOTTOM
        section.left_margin = MARGIN_LEFT
        section.right_margin = MARGIN_RIGHT

    def _setup_styles(self):
        """Setup document styles"""
        normal = self.doc.styles['Normal']
        normal.font.name = 'Times New Roman'
        normal.font.size = Pt(FONT_SIZES['small_four'])
        normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    def _decode_unicode(self, text):
        """Decode LaTeX unicode escape sequences"""
        for code, char in self.unicode_map.items():
            text = text.replace(code, char)
        return text

    def _clean_latex(self, text):
        """Remove or convert LaTeX commands to plain text"""
        # Handle unicode escapes first
        text = self._decode_unicode(text)

        # Remove \textbf, \textit, etc.
        text = re.sub(r'\\textbf\{([^}]*)\}', r'\1', text)
        text = re.sub(r'\\textit\{([^}]*)\}', r'\1', text)
        text = re.sub(r'\\emph\{([^}]*)\}', r'\1', text)

        # Remove \autocite and similar
        text = re.sub(r'\\autocite\[[^\]]*\]\{[^}]*\}', '', text)
        text = re.sub(r'\\autocite\{[^}]*\}', '', text)
        text = re.sub(r'\\cite[^\{]*\{[^}]*\}', '', text)

        # Remove \ref
        text = re.sub(r'\\ref\{[^}]*\}', '', text)

        # Remove \hspace, \vspace
        text = re.sub(r'\\hspace\*?\{[^}]*\}', '', text)
        text = re.sub(r'\\vspace\*?\{[^}]*\}', '', text)

        # Remove \centering
        text = re.sub(r'\\centering', '', text)

        # Handle common commands
        text = re.sub(r'\\dots', '...', text)
        text = re.sub(r'\\&', '&', text)
        text = re.sub(r'\\%', '%', text)
        text = re.sub(r'\\\$', '$', text)
        text = re.sub(r'\\#', '#', text)

        # Remove remaining commands
        text = re.sub(r'\\[a-zA-Z]+', '', text)

        # Clean up braces and brackets
        text = text.replace('{', '')
        text = text.replace('}', '')
        text = text.replace('[', '')
        text = text.replace(']', '')

        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    def _parse_math(self, text):
        """Convert simple math expressions"""
        # Subscript/superscript
        text = re.sub(r'_\{([^}]*)\}', r'_\1', text)
        text = re.sub(r'\^\{([^}]*)\}', r'^\1', text)
        text = re.sub(r'_\[([^\]]*)\]', r'_\1', text)
        text = re.sub(r'\^\[([^\]]*)\]', r'^\1', text)

        # Greek letters (simplified)
        greek_map = {
            '\\alpha': 'α', '\\beta': 'β', '\\gamma': 'γ', '\\delta': 'δ',
            '\\epsilon': 'ε', '\\theta': 'θ', '\\lambda': 'λ', '\\mu': 'μ',
            '\\sigma': 'σ', '\\phi': 'φ', '\\psi': 'ψ', '\\omega': 'ω',
            '\\Sigma': 'Σ', '\\Pi': 'Π', '\\Delta': 'Δ', '\\Omega': 'Ω',
        }
        for greek, char in greek_map.items():
            text = text.replace(greek, char)

        # Math symbols
        text = re.sub(r'\\times', '×', text)
        text = re.sub(r'\\geq', '≥', text)
        text = re.sub(r'\\leq', '≤', text)
        text = re.sub(r'\\neq', '≠', text)
        text = re.sub(r'\\pm', '±', text)
        text = re.sub(r'\\rightarrow', '→', text)
        text = re.sub(r'\\leftarrow', '←', text)
        text = re.sub(r'\\Rightarrow', '⇒', text)
        text = re.sub(r'\\Leftarrow', '⇐', text)
        text = re.sub(r'\\infty', '∞', text)

        # Remove inline math delimiters
        text = re.sub(r'\$', '', text)
        text = re.sub(r'\\\(', '', text)
        text = re.sub(r'\\\)', '', text)

        return text

    def _add_heading1(self, text):
        """Add 一级标题 - 三号, 宋体, 加粗居中"""
        text = self._clean_latex(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['three'])
        run.font.bold = True
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(12)
        return p

    def _add_heading2(self, text):
        """Add 二级标题 - 四号, 宋体, 加粗"""
        text = self._clean_latex(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['four'])
        run.font.bold = True
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(6)
        return p

    def _add_heading3(self, text):
        """Add 三级标题 - 小四, 宋体, 加粗"""
        text = self._clean_latex(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['small_four'])
        run.font.bold = True
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        return p

    def _add_body(self, text):
        """Add 正文 - 小四, 宋体, 首行缩进"""
        text = self._clean_latex(text)
        text = self._parse_math(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['small_four'])
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.first_line_indent = FIRST_LINE_INDENT
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        p.paragraph_format.line_spacing = LINE_SPACING
        return p

    def _add_caption(self, text):
        """Add 图题/表题 - 小五, 宋体, 加粗居中"""
        text = self._clean_latex(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['small_five'])
        run.font.bold = True
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        return p

    def _add_reference(self, text):
        """Add 参考文献 - 五号, 宋体"""
        text = self._clean_latex(text)
        if not text:
            return

        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.size = Pt(FONT_SIZES['five'])
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.first_line_indent = Pt(-Pt(21))  # 悬挂缩进
        p.paragraph_format.left_indent = Pt(21)
        return p

    def _process_paragraph(self, para_text):
        """Process a paragraph of text"""
        # Check for section commands
        chapter_match = re.match(r'\\chapter\{(.+?)\}', para_text)
        if chapter_match:
            self._add_heading1(chapter_match.group(1))
            return

        section_match = re.match(r'\\section\{(.+?)\}', para_text)
        if section_match:
            self._add_heading2(section_match.group(1))
            return

        subsection_match = re.match(r'\\subsection\{(.+?)\}', para_text)
        if subsection_match:
            self._add_heading3(subsection_match.group(1))
            return

        # Regular paragraph
        self._add_body(para_text)

    def convert(self):
        """Main conversion method"""
        print(f"Reading: {self.tex_file}")

        with open(self.tex_file, 'r', encoding='utf-8') as f:
            content = f.read()

        self._setup_page()
        self._setup_styles()

        # Split content into lines for processing
        lines = content.split('\n')

        in_abstract = False
        abstract_content = []
        in_keywords = False
        keywords_content = []

        for line in lines:
            line = line.strip()

            # Skip empty lines
            if not line:
                continue

            # Detect abstract
            if '\\chapter*{摘要}' in line or '\\chapter*{摘要}\\addcontentsline' in line:
                in_abstract = True
                self._add_heading1('摘要')
                continue

            if in_abstract:
                if line.startswith('\\keywordscn'):
                    # Process abstract content
                    abstract_text = ' '.join(abstract_content)
                    for para in abstract_text.split('. '):
                        if para.strip():
                            self._add_body(para.strip() + '。')
                    in_abstract = False
                    # Process keywords
                    keywords_match = re.search(r'\\keywordscn\{([^}]+)\}', line)
                    if keywords_match:
                        kw_text = '关键词：' + keywords_match.group(1).replace('，', '，')
                        p = self.doc.add_paragraph()
                        run = p.add_run(kw_text)
                        run.font.size = Pt(FONT_SIZES['small_four'])
                        run.font.bold = True
                        run.font.name = '宋体'
                        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
                    continue

                if line.startswith('\\end abstract') or line.startswith('\\chapter*{Abstract}'):
                    in_abstract = False
                    continue

                if line.startswith('\\begin abstract'):
                    continue

                abstract_content.append(line)
                continue

            # Detect English abstract
            if '\\chapter*{Abstract}' in line:
                self._add_heading1('Abstract')
                continue

            if line.startswith('\\keywordsen'):
                keywords_match = re.search(r'\\keywordsen\{([^}]+)\}', line)
                if keywords_match:
                    kw_text = 'Keywords: ' + keywords_match.group(1).replace('，', ', ')
                    p = self.doc.add_paragraph()
                    run = p.add_run(kw_text)
                    run.font.size = Pt(FONT_SIZES['small_four'])
                    run.font.bold = True
                    run.font.name = 'Times New Roman'
                continue

            # Skip commands that aren't content
            if line.startswith('\\documentclass') or line.startswith('\\usepackage'):
                continue
            if line.startswith('\\begin{document}') or line.startswith('\\end{document}'):
                continue
            if line.startswith('\\frontmatter') or line.startswith('\\mainmatter'):
                continue
            if line.startswith('\\backmatter') or line.startswith('\\printbibliography'):
                continue
            if line.startswith('\\tableofcontents'):
                continue

            # Skip figure and table environments
            if line.startswith('\\begin{figure') or line.startswith('\\end{figure}'):
                continue
            if line.startswith('\\begin{longtable') or line.startswith('\\end{longtable}'):
                continue
            if line.startswith('\\begin{table') or line.startswith('\\end{table}'):
                continue
            if line.startswith('\\centering'):
                continue
            if line.startswith('\\includegraphics'):
                continue
            if line.startswith('\\caption'):
                caption_match = re.search(r'\\caption\{([^}]+)\}', line)
                if caption_match:
                    self._add_caption(caption_match.group(1))
                continue

            # Handle section commands
            if re.match(r'\\chapter\{', line):
                match = re.search(r'\\chapter\{(.+?)\}', line)
                if match:
                    self._add_heading1(match.group(1))
                continue

            if re.match(r'\\section\{', line):
                match = re.search(r'\\section\{(.+?)\}', line)
                if match:
                    self._add_heading2(match.group(1))
                continue

            if re.match(r'\\subsection\{', line):
                match = re.search(r'\\subsection\{(.+?)\}', line)
                if match:
                    self._add_heading3(match.group(1))
                continue

            if re.match(r'\\subsubsection\{', line):
                # Treat as regular paragraph with different formatting
                match = re.search(r'\\subsubsection\{(.+?)\}', line)
                if match:
                    self._add_body(match.group(1))
                continue

            # Handle bibliography entries
            if line.startswith('\\bibitem'):
                ref_text = re.sub(r'\\bibitem\[[^\]]*\]', '', line)
                ref_text = re.sub(r'\\bibitem', '', ref_text)
                self._add_reference(ref_text.strip())
                continue

            # Skip pure commands
            if line.startswith('\\') and '{' not in line:
                continue

            # Process regular content
            cleaned = self._clean_latex(line)
            if cleaned and not cleaned.startswith('\\'):
                self._add_body(cleaned)

        # Save document
        print(f"Saving: {self.output_file}")
        self.doc.save(self.output_file)
        print("Conversion complete!")


def main():
    """Main entry point"""
    # File paths
    tex_path = os.path.join(
        os.environ.get('UPLOADS_PATH', r'C:\Users\27159\AppData\Local\Claude-3p\local-agent-mode-sessions\28f2c7b8-6bbb-4363-8bac-f4285a8cf6d5\00000000-0000-4000-8000-000000000001\local_38dcc13b-59b6-4ddd-bc1e-eedf3a764882\uploads'),
        '毕业论文_final.tex'
    )

    output_path = r'D:\LearningResources\毕业论文\毕业论文_final.docx'

    # Check if input exists
    if not os.path.exists(tex_path):
        print(f"Error: Input file not found: {tex_path}")
        sys.exit(1)

    # Create converter and run
    converter = LaTeXToWordConverter(tex_path, output_path)
    converter.convert()


if __name__ == '__main__':
    main()
