"""Recheck Lean and ensure every named result in the paper has an axiom report."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'lean' / 'CoalgebraicQuotienting.lean'
paper = (ROOT / 'paper' / 'paper.tex').read_text()
cited = set(re.findall(r'\\leanname\{([\w.]+)\}', paper))
if not cited:
    raise SystemExit('No cited Lean declarations')
for version in sys.argv[1:] or [(ROOT / 'lean-toolchain').read_text().strip()]:
    run = subprocess.run(['lean', '+' + version, '-DwarningAsError=true', str(source)],
                         cwd=ROOT, text=True, stdout=subprocess.PIPE)
    if run.returncode:
        raise SystemExit(run.stdout)
    checked = set()
    for line in run.stdout.splitlines():
        match = re.fullmatch(r"'CoalgebraicQuotienting\.([\w.]+)' (?:does not depend on any axioms|depends on axioms: \[(.*?)\])", line)
        if not match:
            raise SystemExit('Unexpected Lean output: ' + line)
        if match[2] and set(match[2].split(', ')) - {'propext', 'Quot.sound'}:
            raise SystemExit('Review axiom dependencies: ' + line)
        checked.add(match[1])
    if checked != cited:
        raise SystemExit(f'Paper / Lean name mismatch: {checked ^ cited}')
    print(f'{version} checked all {len(checked)} cited declarations.')
