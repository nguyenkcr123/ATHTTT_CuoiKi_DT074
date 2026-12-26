// Functional DOM-contract check with the actual web API; no browser layout claims.
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
class Element {
  constructor() { this.children=[]; this.textContent=''; this.value=''; this.style={}; this.disabled=false; this.files=[]; this.classList={add(){},remove(){},toggle(){}}; }
  addEventListener(name,fn) {this[name]=fn;}
  append(...nodes) {this.children.push(...nodes);}
  replaceChildren(...nodes) {this.children=nodes;}
  focus() {}
  setSelectionRange(start,end) {this.selection=[start,end];}
  scrollIntoView() {}
}
const elements = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const document = {getElementById(id){assert.ok(elements[id],`Missing element ${id}`);return elements[id];},createElement(){return new Element();}};
const context={document, console, encodeURIComponent, fetch:(url,options)=>fetch((process.env.DT074_TEST_URL||'http://127.0.0.1:8766')+url,options)};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],context);
function allText(element){return [element.textContent,...element.children.map(allText)].join('\n');}
(async()=>{
  assert.ok(!html.includes('sample-type') && !html.includes('<select'));
  elements.file.files=[{name:'student_input.java',size:1000,text:async()=>fs.readFileSync(path.join(__dirname,'samples/SqlInjection.java'),'utf8')}];
  await elements.file.change();
  assert.ok(elements.code.value.includes('statement.executeQuery(query)'));
  await elements.run.onclick();
  assert.equal(elements.rows.children.length,4);
  let output=allText(elements.locations);
  assert.ok(output.includes('CWE-89') && output.includes('Dòng 6') && output.includes('Dòng 8'));
  assert.ok(elements['analysis-detail'].textContent.includes('8'));
  const jump=elements.locations.children[0].children.find(x=>typeof x.onclick==='function');
  jump.onclick();
  const [start,end]=elements.code.selection;
  assert.ok(elements.code.value.slice(start,end).includes('statement.executeQuery(query)'));
  elements.file.files=[{name:'student_fixed.java',size:1000,text:async()=>fs.readFileSync(path.join(__dirname,'samples/SqlFixed.java'),'utf8')}];
  await elements.file.change();
  await elements.run.onclick();
  assert.equal(elements.rows.children.length,4);
  assert.equal(elements.locations.children.length,0);
  assert.equal(elements.run.disabled,false);
  assert.ok(elements['analysis-detail'].textContent.length>0);
  elements.code.value='';
  await elements.run.onclick();
  assert.ok(elements.status.textContent.length>0);
  console.log('PASS: uploaded Java -> unified result, four predictions, source/sink evidence, jump to line, fixed file, empty input');
})().catch(error=>{console.error(error);process.exitCode=1;});
