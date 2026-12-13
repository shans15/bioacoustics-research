# paper/Makefile — build all professor-deliverable PDFs
#
# Prerequisites (install once):
#   npm install -g @marp-team/marp-cli   # slides → PDF
#   brew install tectonic                # LaTeX engine for pandoc prose → PDF
#
# Usage:
#   make html     # HTML versions (zero install, open in browser → Print → Save as PDF)
#   make pdf      # PDF versions (requires tectonic + marp-cli)
#   make slides   # Slides PDFs only (requires marp-cli)
#   make docx     # DOCX versions (zero install, open in Word/Pages)
#   make all      # html + slides (safe default; always works)
#   make clean    # remove build/

PANDOC     := pandoc
MARP       := marp
TECTONIC   := tectonic
OUTDIR     := build

# Pandoc prose flags (HTML — zero install)
HTML_FLAGS := --standalone --toc --toc-depth=2 \
              --metadata title="" \
              --css=https://cdn.jsdelivr.net/npm/github-markdown-css/github-markdown.css \
              --variable=margin:1in

# Pandoc prose flags (PDF via tectonic, pdflatex mode; Lua filter converts Unicode
# symbols to LaTeX math before the engine sees them, avoiding font/encoding errors)
PDF_FLAGS  := --standalone --toc --toc-depth=2 \
              --pdf-engine=tectonic \
              --lua-filter=scripts/unicode-to-latex.lua \
              -V geometry:margin=1in \
              -V fontsize=11pt \
              -V colorlinks=true \
              -V urlcolor=blue

# Source documents
PROSE_DOCS := \
    lit-review/lit_review.md \
    proposal/proposal.md \
    methods/methods.md \
    supplementary/supplementary.md \
    abstract/dclde_abstract.md \
    repro/REPRODUCE.md \
    repro/SEEDS.md \
    repro/COMPUTE.md \
    STATE.md \
    CALLOUTS.md

SLIDE_DOCS := \
    slides/advisor_deck.md \
    slides/conference_deck.md

# Derived output lists
HTML_OUTS  := $(patsubst %.md,$(OUTDIR)/%.html,$(PROSE_DOCS))
PDF_OUTS   := $(patsubst %.md,$(OUTDIR)/%.pdf,$(PROSE_DOCS))
SLIDE_PDFS := $(patsubst %.md,$(OUTDIR)/%.pdf,$(SLIDE_DOCS))
DOCX_OUTS  := $(patsubst %.md,$(OUTDIR)/%.docx,$(PROSE_DOCS))

.PHONY: all html pdf slides docx clean check

# Default: HTML + slides (always works without LaTeX)
all: html slides
	@echo ""
	@echo "Built in $(OUTDIR)/. Open .html files in a browser and File→Print→Save as PDF."
	@echo "Open .pdf slide files directly."

html: $(HTML_OUTS)
pdf:  $(PDF_OUTS) slides
slides: $(OUTDIR)/slides/advisor_deck.pdf $(OUTDIR)/slides/conference_deck.pdf
docx: $(DOCX_OUTS)

# Check prerequisites
check:
	@echo "=== Tool availability ==="
	@$(PANDOC) --version | head -1 || echo "MISSING: pandoc (brew install pandoc)"
	@$(MARP)   --version 2>/dev/null || echo "MISSING: marp-cli (npm install -g @marp-team/marp-cli)"
	@$(TECTONIC) --version 2>/dev/null || echo "MISSING: tectonic (brew install tectonic) — needed for 'make pdf'"

# Create output subdirectories
$(OUTDIR)/%.html: %.md
	@mkdir -p $(dir $@)
	$(PANDOC) $(HTML_FLAGS) $< -o $@
	@echo "  ✓ $@"

$(OUTDIR)/%.pdf: %.md
	@mkdir -p $(dir $@)
	$(PANDOC) $(PDF_FLAGS) $< -o $@
	@echo "  ✓ $@"

$(OUTDIR)/slides/advisor_deck.pdf: slides/advisor_deck.md
	@mkdir -p $(OUTDIR)/slides
	$(MARP) --pdf --allow-local-files $< -o $@
	@echo "  ✓ $@"

$(OUTDIR)/slides/conference_deck.pdf: slides/conference_deck.md
	@mkdir -p $(OUTDIR)/slides
	$(MARP) --pdf --allow-local-files $< -o $@
	@echo "  ✓ $@"

$(OUTDIR)/%.docx: %.md
	@mkdir -p $(dir $@)
	$(PANDOC) --standalone $< -o $@
	@echo "  ✓ $@"

clean:
	rm -rf $(OUTDIR)
	@echo "Cleaned $(OUTDIR)/"
