PYTHON ?= python

all: numbers assets todos check main.pdf

numbers:
	$(PYTHON) make_numbers.py

assets:
	$(PYTHON) sync_assets.py

todos:
	$(PYTHON) make_todo_list.py

check:
	$(PYTHON) check_numbers.py

main.pdf: main.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

tectonic: numbers assets todos check
	.tools/tectonic/tectonic.exe main.tex --keep-logs --keep-intermediates

clean:
	latexmk -C
