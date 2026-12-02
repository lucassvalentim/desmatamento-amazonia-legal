from common import *
import requests, hashlib, json, datetime, zipfile

def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix+'.part')
    with requests.get(url, stream=True, timeout=(30,180)) as r:
        r.raise_for_status()
        with temp.open('wb') as f:
            for chunk in r.iter_content(1024*1024): f.write(chunk)
    if not zipfile.is_zipfile(temp):
        temp.unlink(); raise ValueError(f'Não é ZIP: {url}')
    temp.replace(dest)
    with zipfile.ZipFile(dest) as z:
        for member in z.infolist():
            if not (dest.parent/member.filename).resolve().is_relative_to(dest.parent.resolve()): raise ValueError('Caminho ZIP inválido')
        z.extractall(dest.parent/dest.stem)
    with dest.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(url=url,file=str(dest.relative_to(ROOT)),sha256=digest,downloaded_at=datetime.datetime.now(datetime.timezone.utc).isoformat())

if __name__=='__main__':
    manifest=[]
    for key,folder,name in [('boundary_url','ibge','boundary.zip'),('municipalities_url','ibge','municipalities.zip'),('prodes_url','inpe','prodes.zip')]:
        url=CFG['sources'][key]
        if url: manifest.append(download(url,RAW/folder/name))
        else: print('PRODES: download manual necessário; consulte README.')
        (RAW/'manifest.json').write_text(json.dumps(manifest,indent=2))
