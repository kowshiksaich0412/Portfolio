"""Import only reviewed public certificate JPEGs, without altering image pixels."""
from pathlib import Path
import argparse
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('asset_import', ROOT / 'scripts/import-assets.py')
asset_import = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asset_import)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'data/credentials.json').read_text(encoding='utf-8'))
    config_path = ROOT / 'site-config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    approved = set(config.get('public_assets', []))
    imported = 0
    for record in manifest['learning'] + manifest['internship_documents']:
        if not record.get('asset'):
            print(f'Kept private: {record["id"]}; only completion details will be displayed.')
            continue
        relative = Path(record['asset'])
        if relative.is_absolute() or '..' in relative.parts or relative.parent.as_posix() != 'assets/images/certifications' or relative.suffix != '.jpg':
            raise ValueError('Invalid public certificate path.')
        source_name = record['source_filename']
        if Path(source_name).name != source_name:
            raise ValueError('Source must be a JPEG filename within the provided directory.')
        source = args.source_dir / source_name
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(asset_import.public_jpeg(source.read_bytes()))
        approved.add(relative.as_posix())
        imported += 1
    config['public_assets'] = sorted(approved)
    config_path.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    print(f'Imported {imported} public certificate images without recompression. Source files were not modified.')

if __name__ == '__main__':
    main()
