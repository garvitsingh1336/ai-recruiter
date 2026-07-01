from fpdf import FPDF
import os

class PresentationPDF(FPDF):
    def header(self):
        # Background
        self.set_fill_color(17, 24, 39) # Dark blue/gray background
        self.rect(0, 0, 297, 210, 'F')
        
    def footer(self):
        self.set_y(-15)
        self.set_text_color(156, 163, 175)
        self.set_font('helvetica', 'I', 10)
        self.cell(0, 10, f'AI Recruiter Pipeline - Page {self.page_no()}', align='R')

pdf = PresentationPDF(orientation='L', unit='mm', format='A4')
pdf.set_auto_page_break(auto=True, margin=15)

def add_slide(title, content_lines, is_title_slide=False):
    pdf.add_page()
    
    if is_title_slide:
        pdf.set_y(80)
        pdf.set_font("helvetica", "B", 36)
        pdf.set_text_color(56, 189, 248) # Light blue accent
        pdf.cell(0, 20, title, align="C", new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("helvetica", "I", 18)
        pdf.set_text_color(243, 244, 246)
        for line in content_lines:
            pdf.cell(0, 10, line, align="C", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_y(20)
        pdf.set_font("helvetica", "B", 24)
        pdf.set_text_color(56, 189, 248)
        pdf.cell(0, 15, title, new_x="LMARGIN", new_y="NEXT")
        
        pdf.line(10, 38, 287, 38)
        pdf.set_draw_color(56, 189, 248)
        pdf.set_y(45)
        
        pdf.set_font("helvetica", "", 14)
        pdf.set_text_color(243, 244, 246)
        for line in content_lines:
            if line.startswith("- "):
                pdf.set_x(15)
                pdf.cell(5, 8, "- ")
                pdf.multi_cell(0, 8, line[2:], new_x="LMARGIN", new_y="NEXT")
            elif line.startswith("> "):
                pdf.set_x(15)
                pdf.set_text_color(167, 139, 250) # Purple for quotes
                pdf.set_font("helvetica", "I", 14)
                pdf.multi_cell(0, 8, line[2:], new_x="LMARGIN", new_y="NEXT")
                pdf.set_text_color(243, 244, 246)
                pdf.set_font("helvetica", "", 14)
            elif line.startswith("BOLD:"):
                pdf.set_font("helvetica", "B", 14)
                pdf.multi_cell(0, 8, line[5:], new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("helvetica", "", 14)
            elif not line.strip():
                pdf.ln(5)
            else:
                pdf.multi_cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")

# SLIDE 1
add_slide("AI Recruiter: Smart Candidate Ranking", [
    "Ranking candidates the way a great recruiter would.",
    "Not by matching keywords. By understanding who actually fits."
], is_title_slide=True)

# SLIDE 2 - Question 1
add_slide("What is your proposed solution?", [
    "A 3-Layer Hybrid AI Ranking Pipeline that mimics human recruiter logic.",
    "",
    "It combines three distinct evaluation layers:",
    "- Semantic Similarity (30%): Understanding profile context using TF-IDF.",
    "- Structured Scoring (45%): An anti-keyword-stuffing mechanism.",
    "- Behavioral Signals (25%): Measuring actual availability and engagement.",
    "",
    "Output: A fully deterministic, auditable, and scalable offline system that",
    "processes 100K candidates in under 3 minutes on a standard CPU."
])

# SLIDE 3 - Question 2
add_slide("What differentiates your approach from traditional systems?", [
    "- Traditional ATS: Relies on boolean keyword matching. Easily gamed by",
    "  'keyword stuffing'. Ignores career context and availability.",
    "",
    "BOLD:Our Approach Focuses on Intent and Context:",
    "- Title Alignment: A Marketing Manager with 'Python' gets penalized;",
    "  an actual ML Engineer gets rewarded.",
    "- Availability Matters: A perfect profile with a 5% response rate is",
    "  ranked lower than a great profile ready to hire.",
    "- Transparent Reasoning: Every single ranking decision generates an",
    "  auditable, human-readable reasoning string. No black-box AI.",
    "- Production-Ready: Includes a Web UI and offline PDF parser."
])

# SLIDE 4
add_slide("The Problem with Keyword Matching", [
    "What ATS systems see vs. What a great recruiter sees:",
    "",
    "- ATS: 'Python' listed in skills section",
    "- Recruiter: Has Python shipped in production for 5+ years",
    "",
    "- ATS: 'ML' in headline",
    "- Recruiter: Actual ML Engineer title with 60 months in ML roles",
    "",
    "- ATS: 5 years experience",
    "- Recruiter: 5 years at product companies vs. 5 years at outsourcing firms",
    "",
    "BOLD:The result:",
    "An ATS surfaces a Marketing Manager who listed 'Python' and misses",
    "a Senior ML Engineer whose summary doesn't perfectly keyword-match the JD."
])

# SLIDE 3
add_slide("Our Approach: Hybrid Scoring in 3 Layers", [
    "Final Score = 30% Semantic + 45% Structured + 25% Behavioral",
    "",
    "Why 3 layers?",
    "",
    "- Semantic alone: gameable by keyword stuffing in summaries.",
    "- Structured rules alone: misses implicit experience in career descriptions.",
    "- Behavioral signals alone: ignores whether skills actually match the role.",
    "",
    "Each layer catches what the others miss. Together they rank like a human recruiter thinks."
])

# SLIDE 4
add_slide("Layer 1: Semantic Understanding (30%)", [
    "TF-IDF + Cosine Similarity on rich text representations",
    "",
    "What we do:",
    "- Build a text blob for each candidate from title, headline, summary, and skills.",
    "- JD must-have skills are upweighted automatically.",
    "- Fit TF-IDF with bigrams on the full 100K candidate corpus.",
    "- Compute cosine similarity between JD text and each candidate.",
    "",
    "Why TF-IDF and not transformers?",
    "- Challenge requires fully offline, no-network execution.",
    "- Bigram TF-IDF captures compound skills like 'machine learning' perfectly.",
    "- Fast: 100K candidates scored in ~50 seconds on a laptop CPU."
])

# SLIDE 5
add_slide("Layer 2: Structured Scoring (45%)", [
    "The Anti-Keyword-Stuffing Layer: 6 transparent sub-scores.",
    "",
    "- Must-have skill coverage (35%)",
    "- Experience alignment (20%)",
    "- Title alignment (15%) - Primary anti-keyword-stuffing signal",
    "- Industry/domain (10%)",
    "- Education quality (10%)",
    "- Nice-to-have coverage (10%)",
    "",
    "The title alignment mechanism penalizes non-engineering titles heavily. A",
    "Marketing Manager with Python listed cannot game this system."
])

# SLIDE 6
add_slide("Layer 3: Behavioral Signals (25%)", [
    "The Availability Layer",
    "",
    "A perfect-on-paper candidate who hasn't logged in for 6 months and has a",
    "5% recruiter response rate is, for hiring purposes, not actually available.",
    "",
    "- Recruiter response rate (20%)",
    "- Open-to-work flag (15%)",
    "- Activity recency (15%)",
    "- Interview completion rate (15%)",
    "- Notice period (10%)",
    "- GitHub activity (10%)",
    "",
    "Bias protection: No age, gender, name, or ethnicity signals are used. Only",
    "observable professional and platform signals."
])

# SLIDE 7
add_slide("Architecture Overview", [
    "1. JD Parser -> Extracts 9 must-have skills and constraints.",
    "2. Candidate Parser -> Normalizes 100K candidates into structured schemas.",
    "3. TF-IDF Engine -> 30% Semantic Score.",
    "4. Structured Scorer -> 45% Structured Score.",
    "5. Behavioral Scorer -> 25% Behavioral Score.",
    "6. Aggregator -> Computes final weighted score and enforces monotonicity.",
    "",
    "Total runtime: ~2.5 minutes for 100,000 candidates on CPU.",
    "No GPU. No network. Fully offline."
])

# SLIDE 8
add_slide("Results: Top 10 Ranked Candidates", [
    "From the 100,000 candidate dataset:",
    "",
    "1. CAND_0002025 - Senior AI Engineer (5.9 yrs) - Score: 0.6841",
    "2. CAND_0081846 - Lead AI Engineer (6.7 yrs) - Score: 0.6792",
    "3. CAND_0005538 - Senior AI Engineer (5.9 yrs) - Score: 0.6742",
    "4. CAND_0061257 - Staff Machine Learning Engineer (8.0 yrs) - Score: 0.6708",
    "5. CAND_0018499 - Senior Machine Learning Engineer (7.2 yrs) - Score: 0.6592",
    "6. CAND_0006567 - Senior AI Engineer (7.9 yrs) - Score: 0.6545",
    "7. CAND_0088025 - Staff Machine Learning Engineer (8.6 yrs) - Score: 0.6506",
    "",
    "Every top-10 candidate has an actual AI/ML title. No keyword stuffers.",
    "The ranking reflects genuine expertise."
])

# SLIDE 9
add_slide("Transparency: Auditable Reasoning", [
    "Every candidate gets an auditable reasoning string in the CSV:",
    "",
    "BOLD:Rank 1 - CAND_0002025:",
    "> 'Senior AI Engineer with 5.9yrs; 9 of 9 core skills matched; response rate 82%; 65mo ML exp; actively available; notice<=30d.'",
    "",
    "BOLD:A lower-ranked candidate (rank 95):",
    "> 'Marketing Manager with 6.2yrs; 2 of 9 core skills matched; response rate 45%; non-ML title; services-firm background.'",
    "",
    "The recruiter can see exactly why each candidate ranked where they did."
])

# SLIDE 10
add_slide("What Makes This Recruiter-Grade", [
    "- It understands intent, not just words (checks career history, not just skills tags).",
    "- It's resistant to gaming (Title alignment cannot be faked).",
    "- It accounts for actual availability (Response rate separates candidates from ghosts).",
    "- Every decision is explainable (No black box, fully auditable reasoning).",
    "- It scales (100K candidates in 2.5 minutes, offline CPU)."
])

# SLIDE 11
add_slide("Bonus: Web UI & PDF Parser", [
    "Real recruiters don't use terminal scripts.",
    "",
    "We went beyond the requirements and built a fully functional Web App:",
    "- Drag and drop PDF resumes or JSONL data.",
    "- Offline PDF parser extracts text and heuristically maps it to the candidate schema.",
    "- Beautiful, vibrant dark-mode UI with live ranking feedback.",
    "- Powered by a FastAPI backend."
])

pdf.output("presentation.pdf")
print("PDF Presentation successfully generated as presentation.pdf")
