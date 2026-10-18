"""Actual source RPC access and confinement; no model calls."""
import hashlib,importlib.util,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load('source_reader_test_module',BASE/'source_reader.py')
r=load('source_reader_runner',BASE/'runner.py')
class ReaderTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.root=Path(self.temp.name)/'work';self.root.mkdir()
  (self.root/'source.py').write_text('alpha\nbeta\ngamma\n')
  self.reader=m.Reader(self.root);self.addCleanup(self.reader.close)
 def test_current_source_hash_and_pagination(self):
  result=self.reader.call('read_file',{'path':'source.py','max_lines':2})
  self.assertEqual(result['next_line'],3);self.assertEqual(result['lines'][1],{'number':2,'text':'beta'})
  self.assertEqual(result['sha256'],hashlib.sha256((self.root/'source.py').read_bytes()).hexdigest())
  (self.root/'source.py').write_text('changed\n')
  self.assertEqual(self.reader.call('read_file',{'path':'source.py'})['lines'][0]['text'],'changed')
 def test_literal_search_and_directory_include_new_files(self):
  (self.root/'new.py').write_text('untracked')
  entries=self.reader.call('list_directory',{})['entries']
  self.assertIn({'name':'new.py','type':'file'},entries)
  self.assertEqual(self.reader.call('search_file',{'path':'source.py','text':'beta'})['matches'][0]['number'],2)
 def test_escape_symlink_fifo_and_control_paths_rejected(self):
  external=self.root.parent/'secret';external.write_text('secret')
  (self.root/'link').symlink_to(external)
  (self.root/'outside').symlink_to(self.root.parent,target_is_directory=True)
  os.mkfifo(self.root/'pipe')
  for path in ('../secret',str(external),'link','outside/secret','pipe','.git/config','.collab/state.json','a/../source.py'):
   with self.subTest(path=path),self.assertRaises((OSError,ValueError)):
    self.reader.call('read_file',{'path':path})
  self.assertNotIn('link',[x['name'] for x in self.reader.call('list_directory',{})['entries']])
 def test_write_and_command_tools_do_not_exist(self):
  for name in ('write_file','exec','shell','delete_file'):
   with self.assertRaises(ValueError):self.reader.call(name,{'path':'source.py','content':'bad'})
  self.assertEqual((self.root/'source.py').read_text(),'alpha\nbeta\ngamma\n')
 def test_bounded_arguments_and_utf8(self):
  for count in (0,501,True):
   with self.assertRaises(ValueError):self.reader.call('read_file',{'path':'source.py','max_lines':count})
  (self.root/'large').write_bytes(b'a'*(m.MAX_BYTES+1))
  with self.assertRaises(ValueError):self.reader.call('read_file',{'path':'large'})
 def test_actual_stdio_mcp_handshake_and_read(self):
  messages=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'test','version':'1'}}},
    {'jsonrpc':'2.0','method':'notifications/initialized'},
    {'jsonrpc':'2.0','id':2,'method':'tools/list'},
    {'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'read_file','arguments':{'path':'source.py'}}}]
  p=subprocess.run([sys.executable,'-B',str(BASE/'source_reader.py'),'--root',str(self.root)],input='\n'.join(json.dumps(x) for x in messages)+'\n',text=True,capture_output=True,timeout=10,check=True)
  replies=[json.loads(x) for x in p.stdout.splitlines()]
  self.assertEqual([x['id'] for x in replies],[1,2,3])
  self.assertEqual(replies[0]['result']['protocolVersion'],'2024-11-05')
  self.assertTrue(all(x['annotations']['readOnlyHint'] for x in replies[1]['result']['tools']))
  self.assertFalse(replies[2]['result']['isError'])
  self.assertEqual(json.loads(replies[2]['result']['content'][0]['text'])['lines'][0]['text'],'alpha')
 def test_codex_binding_is_required_and_confined(self):
  opts=r.codex_source_options(BASE.parent,self.root)
  values=dict(x.split('=',1) for x in opts if x!='-c')
  self.assertTrue(json.loads(values['mcp_servers.collab_source.required']))
  args=json.loads(values['mcp_servers.collab_source.args'])
  self.assertEqual(args[-2:],['--root',str(self.root)])
  self.assertIn('collab/source_reader.py',r.PROTECTED)
  source=(BASE/'runner.py').read_text()
  self.assertIn("'exec', '--sandbox', 'read-only'",source)
  self.assertNotIn('danger-full-access',source)
if __name__=='__main__':unittest.main()
