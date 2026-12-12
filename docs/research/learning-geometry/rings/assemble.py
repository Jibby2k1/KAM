from pathlib import Path
Path('rings.js').write_text('(() => {\n  const data = '+Path('demo.json').read_text()+';\n'+Path('body.js').read_text())
