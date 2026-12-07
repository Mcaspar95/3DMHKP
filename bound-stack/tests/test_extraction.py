import ast,hashlib,json,unittest
from pathlib import Path
import knapsack_bounds
class ExtractionTests(unittest.TestCase):
 def test_shipped_sources_match_manifest(self):
  root=Path(__file__).resolve().parents[1];pkg=Path(knapsack_bounds.__file__).parent
  for name,record in json.loads((root/'PROVENANCE.json').read_text())['modules'].items():
   expected=record.get('packaged_sha256',record['original_sha256'])
   self.assertEqual(hashlib.sha256((pkg/name).read_bytes()).hexdigest(),expected,name)
 def test_internal_imports_are_relative(self):
  pkg=Path(knapsack_bounds.__file__).parent;modules={p.stem for p in pkg.glob('*.py')}
  for p in pkg.glob('*.py'):
   for node in ast.walk(ast.parse(p.read_text())):
    if isinstance(node,ast.ImportFrom) and node.module in modules:self.assertEqual(node.level,1,(p,node.lineno))
if __name__=='__main__':unittest.main()
