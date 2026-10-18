#!/usr/bin/env python3
"""Worktree-confined read-only MCP server. No shell, writes, network, or symlink traversal."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys

EXCLUDED = {'.git', '.collab', '.worktrees', '.venv', 'venv', 'node_modules', '__pycache__', '.aws', '.codex', '.agents'}
MAX_BYTES = 4 * 1024 * 1024

def integer(args, key, default, maximum):
    n = args.get(key, default)
    if type(n) is not int or not 1 <= n <= maximum:
        raise ValueError(f'{key} must be between 1 and {maximum}')
    return n

class Reader:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
    def close(self):
        os.close(self.fd)
    def parts(self, path, allow_root=False):
        if not isinstance(path, str) or not path or '\x00' in path or '\\' in path:
            raise ValueError('Expected a relative worktree path')
        if allow_root and path == '.':
            return []
        parts = path.split('/')
        if PurePosixPath(path).is_absolute() or any(p in ('', '.', '..') or p in EXCLUDED for p in parts):
            raise ValueError('Path outside allowed worktree source tree')
        return parts
    def open(self, path, directory=False):
        parts = self.parts(path, allow_root=directory)
        fd = os.dup(self.fd)
        try:
            for i, part in enumerate(parts):
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                if directory or i < len(parts) - 1:
                    flags |= os.O_DIRECTORY
                nxt = os.open(part, flags, dir_fd=fd)
                os.close(fd); fd = nxt
            mode = os.fstat(fd).st_mode
            if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
                raise ValueError('Only regular source files/directories are allowed')
            return fd
        except BaseException:
            os.close(fd); raise
    def content(self, path):
        fd = self.open(path)
        with os.fdopen(fd, 'rb') as f:
            data = f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError('File exceeds 4 MiB source limit; request a smaller source artifact')
        return data.decode('utf-8'), hashlib.sha256(data).hexdigest()
    def call(self, name, args):
        if not isinstance(args, dict):
            raise ValueError('Arguments must be an object')
        if name == 'read_file':
            if set(args) - {'path','start_line','max_lines'}: raise ValueError('Unknown arguments')
            start = integer(args,'start_line',1,10_000_000)
            count = integer(args,'max_lines',200,500)
            text, sha = self.content(args['path']); lines = text.splitlines()
            selected=[]; size=0
            for line in lines[start-1:start-1+count]:
                if size + len(line.encode()) > 64_000:
                    if not selected: raise ValueError('Source line exceeds output limit')
                    break
                selected.append(line);size+=len(line.encode())
            end = start - 1 + len(selected)
            return {'path':args['path'],'sha256':sha,'total_lines':len(lines),'start_line':start,
                    'lines':[{'number':start+i,'text':line} for i,line in enumerate(selected)],
                    'next_line':end+1 if end < len(lines) else None}
        if name == 'list_directory':
            if set(args)-{'path','offset','limit'}: raise ValueError('Unknown arguments')
            path=args.get('path','.');offset=args.get('offset',0)
            if type(offset) is not int or offset<0: raise ValueError('Invalid offset')
            limit=integer(args,'limit',200,500); fd=self.open(path,directory=True)
            try:
                items=[]
                for name in sorted(os.listdir(fd)):
                    if name in EXCLUDED: continue
                    info=os.stat(name,dir_fd=fd,follow_symlinks=False)
                    if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
                        items.append({'name':name,'type':'directory' if stat.S_ISDIR(info.st_mode) else 'file'})
                return {'path':path,'entries':items[offset:offset+limit],
                        'next_offset':offset+limit if offset+limit<len(items) else None}
            finally: os.close(fd)
        if name == 'search_file':
            if set(args)-{'path','text','start_line','max_matches'}: raise ValueError('Unknown arguments')
            needle=args['text']
            if not isinstance(needle,str) or not 1<=len(needle)<=1000: raise ValueError('Invalid literal search text')
            start=integer(args,'start_line',1,10_000_000);limit=integer(args,'max_matches',50,100)
            text,sha=self.content(args['path']); matches=[]; next_line=None
            for n,line in enumerate(text.splitlines(),1):
                if n>=start and needle in line:
                    if len(matches)==limit: next_line=n;break
                    matches.append({'number':n,'text':line[:500],'line_truncated':len(line)>500})
            return {'path':args['path'],'sha256':sha,'matches':matches,'next_line':next_line}
        raise ValueError('Unknown read-only tool')

def schema(properties,required=()):
    return {'type':'object','properties':properties,'required':list(required),'additionalProperties':False}
S={'type':'string'};I={'type':'integer'}
TOOLS=[
 {'name':'read_file','description':'Read current worktree source with line numbers and SHA-256. Follow next_line until complete. No shell needed.','inputSchema':schema({'path':S,'start_line':I,'max_lines':I},['path'])},
 {'name':'list_directory','description':'List worktree source files/directories, including untracked files. Symlinks and control/cache directories are excluded.','inputSchema':schema({'path':S,'offset':I,'limit':I})},
 {'name':'search_file','description':'Find literal text within a current source file. Follow next_line for more matches.','inputSchema':schema({'path':S,'text':S,'start_line':I,'max_matches':I},['path','text'])}]
for tool in TOOLS:tool['annotations']={'readOnlyHint':True,'destructiveHint':False,'idempotentHint':True,'openWorldHint':False}

def serve(root):
    reader=Reader(root)
    try:
        for raw in sys.stdin:
            request={}
            try:
                request=json.loads(raw)
                if not isinstance(request,dict):raise ValueError('Expected JSON-RPC object')
                if 'id' not in request:continue
                method=request.get('method');params=request.get('params',{})
                if method=='initialize':
                    result={'protocolVersion':params.get('protocolVersion','2024-11-05'),'capabilities':{'tools':{}},'serverInfo':{'name':'collab-source','version':'1.0.0'}}
                elif method=='ping':result={}
                elif method=='tools/list':result={'tools':TOOLS}
                elif method=='tools/call':
                    try:
                        value=reader.call(params['name'],params.get('arguments',{}))
                        result={'content':[{'type':'text','text':json.dumps(value,ensure_ascii=False)}],'isError':False}
                    except (OSError,ValueError,KeyError) as exc:
                        result={'content':[{'type':'text','text':str(exc)}],'isError':True}
                else:raise ValueError('Unsupported method')
                reply={'jsonrpc':'2.0','id':request['id'],'result':result}
            except (ValueError,KeyError,TypeError) as exc:
                reply={'jsonrpc':'2.0','id':request.get('id') if isinstance(request,dict) else None,'error':{'code':-32600,'message':str(exc)}}
            print(json.dumps(reply,ensure_ascii=False),flush=True)
    finally:reader.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path)
    serve(parser.parse_args().root)
