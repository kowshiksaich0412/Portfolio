"""Import a supplied resume and JPEG portrait without modifying the source files.

The JPEG copy excludes EXIF/XMP, IPTC and comment metadata. Image scan data and
colour profiles are preserved without decoding, resizing or recompression.
"""
from pathlib import Path
import argparse
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]

def public_jpeg(data):
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('The supplied portrait must be a JPEG.')
    result = bytearray(data[:2])
    position = 2
    while position < len(data):
        start = position
        if data[position] != 0xff:
            raise ValueError('Invalid JPEG marker.')
        while position < len(data) and data[position] == 0xff:
            position += 1
        if position == len(data):
            raise ValueError('Incomplete JPEG marker.')
        marker = data[position]
        position += 1
        if marker == 0xda:  # Preserve every byte from start-of-scan onward.
            result.extend(data[start:])
            return bytes(result)
        if marker in {0xd8, 0xd9, 0x01, *range(0xd0, 0xd8)}:
            result.extend(data[start:position])
            continue
        length = int.from_bytes(data[position:position+2], 'big')
        end = position + length
        if length < 2 or end > len(data):
            raise ValueError('Invalid JPEG segment length.')
        if marker not in {0xe1, 0xed, 0xfe}:
            result.extend(data[start:end])
        position = end
    raise ValueError('JPEG image scan was not found.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--photo', type=Path, required=True)
    args = parser.parse_args()
    if not args.resume.read_bytes().startswith(b'%PDF-'):
        raise ValueError('The supplied resume must be a PDF.')
    photo_data = public_jpeg(args.photo.read_bytes())
    resume = ROOT / 'assets/documents/Kowshik-Sai-Chikolu-Resume.pdf'
    photo = ROOT / 'assets/images/profile/kowshik-sai.jpeg'
    resume.parent.mkdir(parents=True, exist_ok=True)
    photo.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.resume, resume)
    photo.write_bytes(photo_data)
    path = ROOT / 'site-config.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    config['public_assets'] = sorted(set(config.get('public_assets', [])) | {resume.relative_to(ROOT).as_posix(), photo.relative_to(ROOT).as_posix()})
    path.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    print('Imported resume and metadata-cleaned JPEG portrait. Source files were not modified.')

if __name__ == '__main__':
    main()
