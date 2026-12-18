#!/usr/bin/env python3
"""Download and verify all files of the official IBM TrajCast MD dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

REPOSITORY = 'ibm-research/trajcast.datasets-arxiv2025'


def checksums(path):
    size = path.stat().st_size
    sha = hashlib.sha256()
    git = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        while chunk := stream.read(1024*1024):
            sha.update(chunk);git.update(chunk)
    return sha.hexdigest(), git.hexdigest()


def inspect_xyz(path):
    frames = 0; atom_counts = set(); horizons = set(); properties = set()
    with path.open() as stream:
        while line := stream.readline():
            if not line.strip():continue
            n = int(line.strip())
            header = stream.readline()
            if not header:raise ValueError(f'Missing XYZ header in {path}')
            if match := re.search(r'(?:^|\s)timestep=([^\s]+)',header):
                horizons.add(float(match.group(1)))
            if match := re.search(r'(?:^|\s)Properties=([^\s]+)',header):
                properties.add(match.group(1))
            for _ in range(n):
                if not stream.readline():raise ValueError(f'Truncated XYZ record in {path}')
            frames += 1;atom_counts.add(n)
    return {'frames':frames,'atom_counts':sorted(atom_counts),'timestep_fs':sorted(horizons),
            'properties':sorted(properties)}


def download(entry, revision, root):
    name = entry['rfilename'];path = root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{urllib.parse.quote(name)}'
    def verify(p):
        sha, git = checksums(p)
        if p.stat().st_size != entry['size']:raise ValueError(f'Size mismatch for {name}')
        expected = entry.get('lfs',{}).get('sha256')
        if (expected and sha!=expected) or (not expected and git!=entry['blobId']):
            raise ValueError(f'Remote checksum mismatch for {name}')
        return sha
    if path.exists():
        sha = verify(path)
    else:
        part = path.with_suffix(path.suffix+'.part')
        for attempt in range(4):
            try:
                request = urllib.request.Request(url+f'?download=true&fresh={time.time_ns()}',
                                                 headers={'User-Agent':'TrajCast-data-download/1.0'})
                with urllib.request.urlopen(request,timeout=180) as source, part.open('wb') as target:
                    while chunk := source.read(1024*1024):target.write(chunk)
                sha = verify(part)
                os.replace(part,path)
                break
            except Exception as exc:
                print(json.dumps({'file':name,'attempt':attempt+1,'error':str(exc)}),flush=True)
                if attempt==3:raise
                time.sleep(2**attempt)
    info = {'url':url,'bytes':path.stat().st_size,'sha256':sha,'remote_integrity_verified':True,
            'remote_lfs_sha256':entry.get('lfs',{}).get('sha256'),'remote_git_blob_id':entry['blobId']}
    if path.suffix=='.extxyz':info.update(inspect_xyz(path))
    print(json.dumps({'file':name,**info}),flush=True)
    return name,info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPOSITORY}?blobs=true',timeout=60) as response:
        meta=json.load(response)
    manifest={'repository':REPOSITORY,'revision':meta['sha'],'downloaded_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'complete':False,'files':{}}
    path=args.output/'download_manifest.json'
    def save():
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(manifest,indent=2)+'\n');temp.replace(path)
    save()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(download,entry,meta['sha'],args.output) for entry in meta['siblings']]
        for future in as_completed(futures):
            name,info=future.result();manifest['files'][name]=info;save()
    manifest['complete']=True
    manifest['total_bytes']=sum(v['bytes'] for v in manifest['files'].values())
    manifest['total_files']=len(manifest['files']);save()
    print(json.dumps({'complete':True,'files':manifest['total_files'],'bytes':manifest['total_bytes']}),flush=True)


if __name__=='__main__':main()
