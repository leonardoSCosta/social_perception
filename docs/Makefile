# Makefile for compiling all standalone TikZ/PGFPlots figures into PDF and PNG (300 DPI)
TIKZ_DIR := tikz
IMG_DIR  := img
BUILD_DIR := .build

TEX_SOURCES := $(sort $(filter-out $(TIKZ_DIR)/common_style.tex,$(wildcard $(TIKZ_DIR)/*.tex)))
NAMES       := $(basename $(notdir $(TEX_SOURCES)))
PDFS        := $(addprefix $(IMG_DIR)/,$(addsuffix .pdf,$(NAMES)))
PNGS        := $(addprefix $(IMG_DIR)/,$(addsuffix .png,$(NAMES)))

PDFLATEX := pdflatex -interaction=nonstopmode -halt-on-error
PDFTOPPM := pdftoppm -png -r 300 -singlefile

.PHONY: all pdf png clean

all: pdf png

pdf: $(PDFS)

png: $(PNGS)

$(IMG_DIR) $(BUILD_DIR):
	@mkdir -p $@

$(IMG_DIR)/%.pdf: $(TIKZ_DIR)/%.tex $(TIKZ_DIR)/common_style.tex | $(IMG_DIR) $(BUILD_DIR)
	@echo "[TikZ] Compiling $< -> $@"
	@cd $(TIKZ_DIR) && $(PDFLATEX) -output-directory=../$(BUILD_DIR) $(notdir $<) >/dev/null
	@cp $(BUILD_DIR)/$*.pdf $@

$(IMG_DIR)/%.png: $(IMG_DIR)/%.pdf | $(IMG_DIR)
	@echo "[PNG ] Rendering $< -> $@ (300 DPI)"
	@$(PDFTOPPM) $< $(IMG_DIR)/$*

clean:
	@rm -rf $(BUILD_DIR) $(IMG_DIR)

