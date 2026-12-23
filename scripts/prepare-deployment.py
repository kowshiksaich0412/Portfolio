"""Create a fresh allowlisted public package, excluding every authoring/private file."""
from pathlib import Path
import importlib.util
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('validator', ROOT / 'scripts/validate-site.py')
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)

def main():
    errors, _ = validator.validate()
    if errors:
        raise SystemExit('\n'.join(errors))
    # Copy into a fresh directory first. Only this explicitly named build output is replaced.
    with tempfile.TemporaryDirectory(prefix='portfolio-package-', dir=ROOT) as temporary:
        output = Path(temporary)
        for relative in sorted(validator.public_files()):
            source = ROOT / relative
            if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
                raise SystemExit(f'Unsafe source path: {relative}')
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        errors, _ = validator.validate(output, staged=True)
        if errors:
            raise SystemExit('\n'.join(errors))
        target = ROOT / 'dist'
        if target.is_symlink() or target.resolve() != ROOT / 'dist':
            raise SystemExit('Refusing to replace an unexpected deployment directory.')
        if target.exists(): shutil.rmtree(target)
        shutil.copytree(output, target)
    print('Public package ready in dist/. No upload or deployment was performed.')

if __name__ == '__main__': main()
