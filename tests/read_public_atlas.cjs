const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const [folder,out,ids]=process.argv.slice(2);
const config=JSON.parse(fs.readFileSync(path.join(folder,'config.json')));
global.fetch=async name=>new Response(fs.readFileSync(path.join(folder,name)));
let result;
global.self={postMessage(msg){if(msg.error)throw Error(msg.error);result=msg.value;}};
require('../web/inner-ulez/archive-worker.js');
async function query(q){
  await self.onmessage({data:{id:1,value:{base:'',config,query:q}}});
  return result;
}
(async()=>{
  assert.equal((await query({lat:0,lon:0})).found,false);
  assert.equal((await query({id:-1})).found,false);
  for(const id of JSON.parse(ids)){
    const {values,...data}=await query({id});
    assert.equal(data.origin,id);
    fs.writeFileSync(path.join(out,id+'.bin'),values);
    fs.writeFileSync(path.join(out,id+'.json'),JSON.stringify(data));
  }
  assert.equal((await query({lat:51.5166,lon:-.1302})).origin,JSON.parse(ids).at(-1));
})().catch(e=>{console.error(e);process.exitCode=1;});
