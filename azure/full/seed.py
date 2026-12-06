"""Download the existing approved subset inside Azure, checking every image hash."""
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path('/seed/MIDV2020_sample_5GB')
ACCOUNT = 'amlekycdemo2247316687'
CONTAINER = 'azureml-blobstore-f8686f66-f273-4c58-8ed9-3e4584f277cf'
PREFIX = 'ekyc/midv/20261126-run01/'


def main():
    subprocess.run(['az','login','--identity','--client-id',os.environ['EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID'],
                    '--only-show-errors','-o','none'],check=True,stdout=subprocess.DEVNULL)
    token = subprocess.run(['az','account','get-access-token','--resource','https://storage.azure.com/',
                            '--query','accessToken','-o','tsv','--only-show-errors'],
                           capture_output=True,text=True,check=True).stdout.strip()
    with (ROOT/'manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    def download(row):
        relative=PurePosixPath(row['image_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe manifest path')
        path=ROOT.joinpath(*relative.parts)
        if path.is_file() and sha256(path.read_bytes()).hexdigest()==row['sha256']:
            return
        url=f'https://{ACCOUNT}.blob.core.windows.net/{CONTAINER}/'+quote(PREFIX+str(relative),safe='/')
        request=Request(url,headers={'Authorization':'Bearer '+token,'x-ms-version':'2023-11-03'})
        with urlopen(request,timeout=120) as response:contents=response.read()
        if sha256(contents).hexdigest()!=row['sha256']:
            raise ValueError('Downloaded image hash mismatch')
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.pending')
        temporary.write_bytes(contents);temporary.replace(path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index,_ in enumerate(pool.map(download,rows),1):
            if index%100==0:print(f'Verified {index}/{len(rows)} images',flush=True)
    print(json.dumps({'images':len(rows),'sha256_verified':True}),flush=True)


if __name__=='__main__':main()
