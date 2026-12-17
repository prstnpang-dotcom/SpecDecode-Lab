"""Generate TeX while preserving the three previously reviewed manual tables."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/manuscript'
ARCHIVE = ROOT / 'docs/history/paper-pre-math-20261206'


def main():
    old = (ARCHIVE / 'specdecode-full-paper-en.tex').read_text(encoding='utf-8')
    tables = re.findall(r'\\begin\{table\}\[htbp\].*?\\end\{table\}', old, re.S)
    assert len(tables) == 3
    generated = subprocess.run([
        'pandoc', 'specdecode-full-paper-en.md', '--from', 'markdown', '--to', 'latex',
        '--standalone', '--variable', 'mainfont=Times New Roman', '--variable',
        'monofont=Consolas', '--variable', 'papersize=a4', '--variable',
        'colorlinks=true', '--variable', 'linkcolor=blue', '--variable', 'urlcolor=blue',
    ], cwd=DOC, capture_output=True, text=True, encoding='utf-8', check=True).stdout
    generated = generated.replace('\\usepackage{longtable,booktabs,array}',
                                  '\\usepackage{longtable,booktabs,array,tabularx}')
    pattern = r'Table (\d)\. (.*?)\n\n\\begin\{longtable\}.*?\\end\{longtable\}'
    matches = list(re.finditer(pattern, generated, re.S))
    assert len(matches) == 3, 'Pandoc table structure changed; do not overwrite manual layout'
    for match in reversed(matches):
        index = int(match.group(1)) - 1
        caption = match.group(2).replace('\n', ' ')
        table = tables[index].replace('\\begin{table}[htbp]',
            '\\begin{table}[htbp]\n\\centering\n\\caption{' + caption + '}\n\\medskip')
        generated = generated[:match.start()] + table + generated[match.end():]
    # Larger labels and deliberate wrapping keep the wide performance table readable.
    generated = generated.replace('\\scriptsize\n\\begin{tabularx}',
                                  '\\footnotesize\n\\begin{tabularx}')
    generated = generated.replace('Method & Ratio of mean latencies & Mean of source ratios & Source range\n& Sources slower than AR & Selector action',
        'Method & \\shortstack{Ratio of mean\\\\latencies} & \\shortstack{Mean of\\\\source ratios} & Source range\n& \\shortstack{Sources slower\\\\than AR} & Selector action')
    (DOC / 'specdecode-full-paper-en.tex').write_text(generated, encoding='utf-8')
    for _ in range(2):
        completed = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error',
            '-output-directory=../../output/pdf', 'specdecode-full-paper-en.tex'],
            cwd=DOC, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if completed.returncode:
            print(completed.stdout[-6000:])
            raise SystemExit(completed.returncode)
    print('\n'.join(completed.stdout.splitlines()[-8:]))


if __name__ == '__main__':
    main()
